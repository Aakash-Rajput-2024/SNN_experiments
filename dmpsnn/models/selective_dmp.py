"""Selective-DMP — an input-selective slow memory on top of DMP-SNN.

DMP-SNN's slow memory is a *frozen* linear (LTI) Legendre state-space: every
timestep's drive is written with the same fixed ``B_bar``, so the memory cannot
prioritise salient inputs or ignore distractors. Selective-DMP fixes this the way
Mamba made SSMs selective — but *conservatively*: keep the Legendre ``A_bar``
FROZEN (preserving the provable long-memory / stable gradient), and make only the
**write** input-dependent via a content gate ``g[k] = 2*sigmoid(W_g x[k])``.

Slogan: **gate the write, freeze the read.**

Two modes:
    gate_mode="scalar"  (default, headline): g[k] is a scalar per step. The drive
        becomes g[k]*u[k]; since g depends on the *input* (not the state), the
        system stays LTI in the gated drive, so the existing parallel FFT memory
        (``LMUFFTMemory``) is reused verbatim — trains at ~DMP-SNN speed.
    gate_mode="per_dim" (ablation): g[k] in R^d gives an input-dependent B_bar,
        which is no longer LTI → uses the sequential ``SelectiveLMUMemory`` scan.

Init note: after the normal trunc_normal init, W_g is explicitly ZEROED, so
g[k] == 2*sigmoid(0) == 1 for all inputs. At initialization Selective-DMP is
therefore *bit-identical* to DMP-SNN — any measured gain is attributable to
learned selectivity, and a trained DMP checkpoint can be warm-started in with
``strict=False`` (only the zeroed W_g weights are missing).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_

from dmpsnn.core import LMUFFTMemory, SelectiveLMUMemory, multi_step_lif
from dmpsnn.models import register


class SelectiveLMUCell(nn.Module):
    """One Selective-DMP layer: gated LMU memory + fast feedforward + LIF spike."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        memory_size: int,
        seq_len: int,
        theta: float,
        tau: float = 2.0,
        gate_mode: str = "scalar",
    ) -> None:
        super().__init__()
        assert gate_mode in ("scalar", "per_dim")
        self.gate_mode = gate_mode
        self.hidden_size = hidden_size
        self.memory_size = memory_size
        gate_dim = 1 if gate_mode == "scalar" else memory_size
        self.gate_dim = gate_dim

        # Input → scalar memory drive (paper: W_u)
        self.W_u = nn.Linear(input_size, 1)
        self.f_u = nn.ReLU()

        # NEW: input → write gate (paper analogue of Mamba's input-dependent Δ/B)
        self.W_g = nn.Linear(input_size, gate_dim)

        # Fast feedforward path (paper: W_x)
        self.W_x = nn.Linear(input_size, hidden_size)

        # Memory readout (paper: self.weight)
        self.weight = nn.Linear(memory_size, hidden_size)

        # Frozen LMU memory: parallel FFT form for the scalar gate; recurrent
        # scan for the per-dim (matrix-valued B_bar) gate.
        self.memory = LMUFFTMemory(memory_size, seq_len, theta)
        if gate_mode == "per_dim":
            self.memory_scan = SelectiveLMUMemory(memory_size, theta)

        self.tau = float(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) → spikes: (B, T, hidden_size)."""
        u = self.f_u(self.W_u(x))              # (B, T, 1)  drive, as DMP-SNN
        g = 2.0 * torch.sigmoid(self.W_g(x))   # (B, T, gate_dim), == 1 at init

        if self.gate_mode == "scalar":
            # LTI in the gated drive → reuse the parallel FFT memory verbatim.
            m = self.memory(g * u)             # (B, T, d)
        else:
            # Input-dependent B_bar → sequential scan.
            m = self.memory_scan(u, g)         # (B, T, d)

        pre = self.W_x(x) + self.weight(m)     # (B, T, H)
        return multi_step_lif(pre, tau=self.tau, detach_reset=True)


@register("selective_dmp")
class SelectiveDMPSNN(nn.Module):
    """Selective-DMP: 2-layer SelectiveLMUCell + mean-over-time readout.

    Structurally identical to :class:`DMPSNN` (same submodule names, forward
    bookkeeping and op accounting) so a DMP-SNN state_dict loads with
    ``strict=False``. Adds the ``gate_mode`` hyperparameter.
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_sizes: list = None,
        num_classes: int = 10,
        n_steps: int = 784,
        mem_dim: int = 100,
        mem_theta: float = 300.0,
        tau: float = 2.0,
        dropout: float = 0.0,
        init_std: float = 0.02,
        gate_mode: str = "scalar",
        # swallow baseline-only kwargs (same set DMPSNN tolerates)
        beta: float = 0.5,
        threshold: float = 1.0,
        alpha: float = 2.0,
        reset: str = "subtract",
        learn_beta: bool = False,
        readout_beta: float = 0.9,
        mem_update_interval: int = 1,
        max_delay: int = 16,
        **_extra,
    ) -> None:
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [200, 200]
        self.input_size = int(input_size)
        self.hidden_sizes = list(hidden_sizes)
        self.num_classes = int(num_classes)
        self.n_steps = int(n_steps)
        self._mem_dim = int(mem_dim)
        self._mem_theta = float(mem_theta)
        self._tau = float(tau)
        self.gate_mode = str(gate_mode)
        self._gate_dim = 1 if self.gate_mode == "scalar" else self._mem_dim

        # Build layers (subclasses override _make_cell to swap the cell type)
        self.layers = nn.ModuleList()
        in_f = self.input_size
        for h in self.hidden_sizes:
            self.layers.append(self._make_cell(in_f, h))
            in_f = h

        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.dense = nn.Linear(self.hidden_sizes[-1], self.num_classes)

        # Paper weight init: trunc_normal
        self._init_std = float(init_std)
        self.apply(self._init_weights)

        # Then zero the gates so g == 1 everywhere → exact reduction to DMP-SNN.
        for layer in self.layers:
            nn.init.zeros_(layer.W_g.weight)
            nn.init.zeros_(layer.W_g.bias)

        # Bookkeeping for op_stats (populated by forward)
        self._last_spikes: List[float] = [0.0] * len(self.hidden_sizes)
        self._input_events: float = 0.0

    def _make_cell(self, in_f: int, h: int) -> nn.Module:
        return SelectiveLMUCell(in_f, h, self._mem_dim, self.n_steps, self._mem_theta,
                                self._tau, gate_mode=self.gate_mode)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self._init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def io_dims(self) -> List[Tuple[int, int]]:
        dims = [self.input_size] + self.hidden_sizes
        return [(dims[i], dims[i + 1]) for i in range(len(self.hidden_sizes))]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, input_size) → logits: (B, num_classes)."""
        b = x.shape[0]
        input_events = (x != 0).sum().float() / b

        for i, layer in enumerate(self.layers):
            x = layer(x)                       # (B, T, H)
            self._last_spikes[i] = float(x.detach().sum() / b)
            if i == 0 and len(self.layers) > 1:
                x = self.dropout(x)

        self._input_events = float(input_events.detach())

        logits = self.dense(x)                 # (B, T, C)
        return logits.mean(dim=1)              # (B, C)

    # ---- op accounting (mirrors DMPSNN; only the gate cost is added) ----
    def dense_extra_per_step(self) -> float:
        gd = self._gate_dim
        return float(sum(
            i * 1                              # W_u drive
            + i * gd + gd                      # W_g matvec + gate multiply (NEW)
            + self._mem_dim * self._mem_dim    # A_bar matvec
            + self._mem_dim * o                # W_m readout
            for i, o in self.io_dims()
        ))

    def syn_extra(self) -> float:
        return self.dense_extra_per_step() * self.n_steps

    def op_stats(self) -> Dict[str, float]:
        io = self.io_dims()
        t = self.n_steps
        dense_ff = sum(i * o for i, o in io) * t
        dense = dense_ff + self.dense_extra_per_step() * t

        syn = 0.0
        in_act = self._input_events
        for li, (_, o) in enumerate(io):
            syn += in_act * o
            in_act = self._last_spikes[li]
        syn += self.syn_extra()

        return dict(
            dense_macs=float(dense),
            syn_ops=float(syn),
            mean_spikes=float(sum(self._last_spikes)),
            input_events=float(self._input_events),
        )
