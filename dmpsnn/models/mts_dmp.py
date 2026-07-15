"""Multi-Timescale DMP — a temporal hierarchy of memory on top of DMP-SNN.

DMP-SNN has exactly two timescales: a *memoryless* fast feedforward path
(``W_x``) and a *long* frozen Legendre memory (θ=300). This module adds cheap,
DMP-neutral-at-init extensions along two axes the user asked for:

  * **Fast-branch enrichment** — give the fast path its own short memory:
      - ``dmp_ada``  : spike-frequency-adaptation neuron (``multi_step_alif``);
                       per-neuron adaptive threshold, spike-driven, O(H)/step,
                       neuromorphic-native ("ideal on current hardware").
      - ``dmp_conv`` : a small causal depthwise conv over the fast path — a few
                       -step local receptive field, pure GEMM, fully parallel
                       (GPU-throughput-native). Init to a delta ⇒ identity.
  * **A medium-timescale "middle" branch** (a *third* pathway between fast and
    slow), in two flavours:
      - ``dmp_tri``     : a 2nd, smaller **FFT-parallel** Legendre memory (θ≈40).
                          Medium timescale, still cheap to compute.
      - ``dmp_tri_sel`` : the middle branch as a **selective sequential** scan
                          (input-gated write = distractor rejection) — where
                          selectivity actually has a job. More expressive, slower.

Flagship combinations:
  * ``mts_dmp``    = slow LMU + parallel medium branch + adaptive neuron
                     (the cheap, mostly-parallel full hierarchy).
  * ``mts_seldmp`` = **selective slow write** + selective medium branch + adaptive
                     neuron (the richest "as slow as slow" model).

Every model here is **bit-identical to ``dmp_snn`` at initialization** (γ=0,
conv=delta, ``weight_mid``=0, slow gate ``W_g``=0), so a trained DMP checkpoint
warm-starts any of them with ``strict=False`` (only the new params are missing).
No existing model is modified — these are all new registrations.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dmpsnn.core import (
    LMUFFTMemory,
    SelectiveLMUMemory,
    multi_step_alif,
    multi_step_lif,
)
from dmpsnn.models import register
from dmpsnn.models.dmp_snn import DMPSNN, SpikingLMUFFTCell
from dmpsnn.models.selective_dmp import SelectiveDMPSNN, SelectiveLMUCell


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _delta_init_(conv: nn.Conv1d) -> None:
    """Init a causal depthwise conv to the identity (delta on the newest tap)."""
    nn.init.zeros_(conv.weight)
    conv.weight.data[:, :, -1] = 1.0        # weight (H,1,k): last tap = current step
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)


# --------------------------- shared sub-modules ---------------------------
class MediumBranch(nn.Module):
    """A medium-timescale memory pathway: drive → LMU(θ_mid) → readout.

    ``mode="parallel"`` uses the FFT LMU (cheap); ``mode="selective"`` uses the
    input-gated sequential scan. The readout ``weight_mid`` is zeroed by the
    owning model at init, so the whole branch contributes exactly nothing until
    training moves it — preserving the reduce-to-DMP property.
    """

    def __init__(self, input_size: int, hidden_size: int, mem_dim_mid: int,
                 seq_len: int, theta_mid: float, mode: str = "parallel") -> None:
        super().__init__()
        assert mode in ("parallel", "selective")
        self.mode = mode
        self.f_u = nn.ReLU()
        self.W_u_mid = nn.Linear(input_size, 1)
        self.weight_mid = nn.Linear(mem_dim_mid, hidden_size)
        if mode == "parallel":
            self.memory_mid = LMUFFTMemory(mem_dim_mid, seq_len, theta_mid)
        else:
            self.memory_mid = SelectiveLMUMemory(mem_dim_mid, theta_mid)
            self.W_g_mid = nn.Linear(input_size, 1)   # scalar write gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.f_u(self.W_u_mid(x))                  # (B, T, 1)
        if self.mode == "parallel":
            m = self.memory_mid(u)
        else:
            g = 2.0 * torch.sigmoid(self.W_g_mid(x))   # == 1 at init (W_g_mid zeroed)
            m = self.memory_mid(u, g)
        return self.weight_mid(m)                       # (B, T, H)

    def zero_readout(self) -> None:
        nn.init.zeros_(self.weight_mid.weight)
        nn.init.zeros_(self.weight_mid.bias)
        if hasattr(self, "W_g_mid"):
            nn.init.zeros_(self.W_g_mid.weight)
            nn.init.zeros_(self.W_g_mid.bias)


def _causal_conv(conv: nn.Conv1d, k: int, y: torch.Tensor) -> torch.Tensor:
    """Apply a causal depthwise conv along time to y (B, T, H)."""
    z = y.transpose(1, 2)                # (B, H, T)
    z = F.pad(z, (k - 1, 0))             # left-pad → causal, output length stays T
    z = conv(z)
    return z.transpose(1, 2)             # (B, T, H)


# ------------------------------ DMP-backbone cell ------------------------------
class MTSDMPCell(SpikingLMUFFTCell):
    """DMP cell + optional adaptive neuron, causal fast conv, and medium branch."""

    def __init__(self, input_size, hidden_size, memory_size, seq_len, theta,
                 tau=2.0, adaptive=False, conv_kernel=0, mid_mode=None,
                 mem_dim_mid=32, theta_mid=40.0):
        super().__init__(input_size, hidden_size, memory_size, seq_len, theta, tau)
        self.adaptive = bool(adaptive)
        self.conv_kernel = int(conv_kernel)
        self.mid_mode = mid_mode

        if self.adaptive:
            self.gamma = nn.Parameter(torch.zeros(hidden_size))          # per-neuron, init 0
            self.rho_logit = nn.Parameter(torch.tensor(_logit(0.97)))    # adaptation decay
        if self.conv_kernel:
            self.fast_conv = nn.Conv1d(hidden_size, hidden_size,
                                       self.conv_kernel, groups=hidden_size, bias=True)
            _delta_init_(self.fast_conv)                                 # identity at init
        if self.mid_mode is not None:
            self.mid = MediumBranch(input_size, hidden_size, mem_dim_mid,
                                    seq_len, theta_mid, mode=self.mid_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.f_u(self.W_u(x))                       # (B, T, 1) slow drive
        m = self.memory(u)                              # (B, T, d) slow Legendre memory
        fast = self.W_x(x)
        if self.conv_kernel:
            fast = _causal_conv(self.fast_conv, self.conv_kernel, fast)
        pre = fast + self.weight(m)
        if self.mid_mode is not None:
            pre = pre + self.mid(x)                      # + medium-timescale current
        if self.adaptive:
            return multi_step_alif(pre, self.gamma, torch.sigmoid(self.rho_logit),
                                   tau=self.tau, detach_reset=True)
        return multi_step_lif(pre, tau=self.tau, detach_reset=True)


# ------------------------- Selective-backbone cell -------------------------
class MTSSelectiveCell(SelectiveLMUCell):
    """Selective-DMP cell (gated slow write) + medium branch + adaptive neuron."""

    def __init__(self, input_size, hidden_size, memory_size, seq_len, theta,
                 tau=2.0, gate_mode="scalar", adaptive=True, conv_kernel=0,
                 mid_mode="selective", mem_dim_mid=32, theta_mid=40.0):
        super().__init__(input_size, hidden_size, memory_size, seq_len, theta,
                         tau, gate_mode=gate_mode)
        self.adaptive = bool(adaptive)
        self.conv_kernel = int(conv_kernel)
        self.mid_mode = mid_mode
        if self.adaptive:
            self.gamma = nn.Parameter(torch.zeros(hidden_size))
            self.rho_logit = nn.Parameter(torch.tensor(_logit(0.97)))
        if self.conv_kernel:
            self.fast_conv = nn.Conv1d(hidden_size, hidden_size,
                                       self.conv_kernel, groups=hidden_size, bias=True)
            _delta_init_(self.fast_conv)
        if self.mid_mode is not None:
            self.mid = MediumBranch(input_size, hidden_size, mem_dim_mid,
                                    seq_len, theta_mid, mode=self.mid_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.f_u(self.W_u(x))
        g = 2.0 * torch.sigmoid(self.W_g(x))            # == 1 at init (W_g zeroed by model)
        m = self.memory(g * u) if self.gate_mode == "scalar" else self.memory_scan(u, g)
        fast = self.W_x(x)
        if self.conv_kernel:
            fast = _causal_conv(self.fast_conv, self.conv_kernel, fast)
        pre = fast + self.weight(m)
        if self.mid_mode is not None:
            pre = pre + self.mid(x)
        if self.adaptive:
            return multi_step_alif(pre, self.gamma, torch.sigmoid(self.rho_logit),
                                   tau=self.tau, detach_reset=True)
        return multi_step_lif(pre, tau=self.tau, detach_reset=True)


# ------------------------------- DMP-backbone models -------------------------------
class _MTSDMPBase(DMPSNN):
    """DMP-SNN with configurable fast-branch / medium-branch extensions.

    Subclasses flip the class attributes. All extensions are DMP-neutral at init
    (γ=0, conv=delta, ``weight_mid``=0), so each model reduces exactly to DMP-SNN.
    """

    _adaptive = False
    _conv_kernel = 0            # 0 = off, else kernel size
    _mid_mode = None           # None | "parallel" | "selective"

    def __init__(self, mem_dim_mid: int = 32, theta_mid: float = 40.0, **kw):
        self._mem_dim_mid = int(mem_dim_mid)
        self._theta_mid = float(theta_mid)
        super().__init__(**kw)
        # apply(_init_weights) randomised the medium Linears — restore DMP-neutral init.
        for layer in self.layers:
            if hasattr(layer, "mid"):
                layer.mid.zero_readout()

    def _make_cell(self, in_f, h):
        return MTSDMPCell(in_f, h, self._mem_dim, self.n_steps, self._mem_theta,
                          self._tau, adaptive=self._adaptive, conv_kernel=self._conv_kernel,
                          mid_mode=self._mid_mode, mem_dim_mid=self._mem_dim_mid,
                          theta_mid=self._theta_mid)

    def dense_extra_per_step(self) -> float:
        base = super().dense_extra_per_step()
        dmid = self._mem_dim_mid
        extra = 0.0
        for i, o in self.io_dims():
            if self._mid_mode is not None:
                extra += i * 1 + dmid * dmid + dmid * o        # W_u_mid + A_bar_mid + readout
                if self._mid_mode == "selective":
                    extra += i * 1 + 1                          # scalar write gate
            if self._conv_kernel:
                extra += self._conv_kernel * o                 # depthwise causal conv
            if self._adaptive:
                extra += o                                     # adaptation trace + threshold
        return base + extra


@register("dmp_ada")
class DMPAdaptive(_MTSDMPBase):
    """DMP-SNN + spike-frequency-adaptation neuron on the fast branch."""
    _adaptive = True


@register("dmp_conv")
class DMPConv(_MTSDMPBase):
    """DMP-SNN + short causal depthwise conv on the fast branch."""
    _conv_kernel = 4


@register("dmp_tri")
class DMPTri(_MTSDMPBase):
    """DMP-SNN + a medium-timescale FFT-parallel Legendre branch (triple pathway)."""
    _mid_mode = "parallel"


@register("dmp_tri_sel")
class DMPTriSel(_MTSDMPBase):
    """DMP-SNN + a selective sequential medium-timescale branch."""
    _mid_mode = "selective"


@register("mts_dmp")
class MTSDMP(_MTSDMPBase):
    """Full cheap hierarchy: slow LMU + parallel medium branch + adaptive neuron."""
    _adaptive = True
    _mid_mode = "parallel"


# --- combination models suggested by the local A/B (conv + medium were the wins) ---
@register("dmp_conv_tri")
class DMPConvTri(_MTSDMPBase):
    """Combine the two standout mechanisms: causal conv fast branch + parallel medium branch."""
    _conv_kernel = 4
    _mid_mode = "parallel"


@register("mts_conv")
class MTSConv(_MTSDMPBase):
    """Conv-flavoured full cheap hierarchy: conv fast branch + adaptive neuron + parallel medium branch."""
    _adaptive = True
    _conv_kernel = 4
    _mid_mode = "parallel"


# ------------------------------ Selective-backbone models ------------------------------
class _MTSSelectiveBase(SelectiveDMPSNN):
    """Selective-DMP with configurable fast-branch / medium-branch extensions.

    Reduces to DMP-SNN at init: the slow gate ``W_g`` is zeroed by
    :class:`SelectiveDMPSNN`, ``weight_mid`` is zeroed here, conv=delta, γ=0.
    """

    _adaptive = False
    _conv_kernel = 0
    _mid_mode = None

    def __init__(self, mem_dim_mid: int = 32, theta_mid: float = 40.0, **kw):
        self._mem_dim_mid = int(mem_dim_mid)
        self._theta_mid = float(theta_mid)
        super().__init__(**kw)
        for layer in self.layers:
            if hasattr(layer, "mid"):
                layer.mid.zero_readout()

    def _make_cell(self, in_f, h):
        return MTSSelectiveCell(in_f, h, self._mem_dim, self.n_steps, self._mem_theta,
                                self._tau, gate_mode=self.gate_mode,
                                adaptive=self._adaptive, conv_kernel=self._conv_kernel,
                                mid_mode=self._mid_mode,
                                mem_dim_mid=self._mem_dim_mid, theta_mid=self._theta_mid)

    def dense_extra_per_step(self) -> float:
        base = super().dense_extra_per_step()              # includes slow selective gate
        dmid = self._mem_dim_mid
        extra = 0.0
        for i, o in self.io_dims():
            if self._mid_mode is not None:
                extra += i * 1 + dmid * dmid + dmid * o     # medium branch
                if self._mid_mode == "selective":
                    extra += i * 1 + 1                      # medium write gate
            if self._conv_kernel:
                extra += self._conv_kernel * o              # depthwise causal conv
            if self._adaptive:
                extra += o                                  # adaptation
        return base + extra


@register("mts_seldmp")
class MTSSelectiveDMP(_MTSSelectiveBase):
    """Richest model: selective slow write + selective medium branch + adaptive neuron."""
    _adaptive = True
    _mid_mode = "selective"


@register("sel_conv")
class SelConv(_MTSSelectiveBase):
    """Rescue test: selective slow write + causal conv fast branch (does conv fix selective's cold start?)."""
    _conv_kernel = 4
