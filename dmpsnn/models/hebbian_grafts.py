"""Hebbian lateral pathway grafted onto DMP-SNN and Selective-DMP.

Two placements, each on both backbones (4 models):

  * fast-branch  — the lateral current is folded straight into the LIF membrane
    (``lif_lateral_scan``), with NO extra readout: the low-rank fast weight *is*
    the recurrent synapse. Cheapest, most hardware-native (sparse spike-driven).
  * third-branch — the lateral pathway gets its own learned readout, so it is a
    distinct associative pathway alongside the feedforward and slow-memory
    currents → "triple memory pathways".

Every graft uses ``LowRankHebbLateral(eta_init=0)`` so at initialization the
lateral term is a no-op and the model reduces EXACTLY to its backbone (DMP-SNN /
Selective-DMP). A backbone checkpoint warm-starts a graft with ``strict=False``
(only the lateral params — which produce zero current — are missing).
"""
from __future__ import annotations

import torch

from dmpsnn.core import LowRankHebbLateral, lif_lateral_scan
from dmpsnn.models import register
from dmpsnn.models.dmp_snn import DMPSNN, SpikingLMUFFTCell
from dmpsnn.models.selective_dmp import SelectiveDMPSNN, SelectiveLMUCell


# ----------------------------- graft cells -----------------------------
class _LateralDMPCell(SpikingLMUFFTCell):
    """DMP cell whose LIF loop also runs a low-rank Hebbian lateral pathway."""

    def __init__(self, input_size, hidden_size, memory_size, seq_len, theta,
                 tau=2.0, rank=16, use_readout=False):
        super().__init__(input_size, hidden_size, memory_size, seq_len, theta, tau)
        self.lateral = LowRankHebbLateral(hidden_size, rank, eta_init=0.0,
                                          use_readout=use_readout)

    def forward(self, x):
        u = self.f_u(self.W_u(x))                      # (B,T,1) drive
        m = self.memory(u)                             # (B,T,d) slow Legendre memory
        pre = self.W_x(x) + self.weight(m)             # fast + slow currents
        return lif_lateral_scan(pre, self.lateral, tau=self.tau, detach_reset=True)


class _LateralSelectiveCell(SelectiveLMUCell):
    """Selective-DMP cell whose LIF loop also runs a low-rank Hebbian lateral pathway."""

    def __init__(self, input_size, hidden_size, memory_size, seq_len, theta,
                 tau=2.0, gate_mode="scalar", rank=16, use_readout=False):
        super().__init__(input_size, hidden_size, memory_size, seq_len, theta,
                         tau, gate_mode=gate_mode)
        self.lateral = LowRankHebbLateral(hidden_size, rank, eta_init=0.0,
                                          use_readout=use_readout)

    def forward(self, x):
        u = self.f_u(self.W_u(x))
        g = 2.0 * torch.sigmoid(self.W_g(x))
        m = self.memory(g * u) if self.gate_mode == "scalar" else self.memory_scan(u, g)
        pre = self.W_x(x) + self.weight(m)
        return lif_lateral_scan(pre, self.lateral, tau=self.tau, detach_reset=True)


# ----------------------------- graft models -----------------------------
class _HebbDMPBase(DMPSNN):
    _use_readout = False

    def __init__(self, rank: int = 16, **kw):
        self._rank = int(rank)
        super().__init__(**kw)

    def _make_cell(self, in_f, h):
        return _LateralDMPCell(in_f, h, self._mem_dim, self.n_steps, self._mem_theta,
                               self._tau, rank=self._rank, use_readout=self._use_readout)

    def dense_extra_per_step(self) -> float:
        base = super().dense_extra_per_step()
        return base + float(sum(layer.lateral.extra_macs_per_step() for layer in self.layers))


@register("hebb_dmp_fast")
class HebbDMPFast(_HebbDMPBase):
    """DMP-SNN + lateral folded into the fast LIF branch (no readout)."""
    _use_readout = False


@register("hebb_dmp_branch")
class HebbDMPBranch(_HebbDMPBase):
    """DMP-SNN + lateral as a dedicated third pathway (own readout)."""
    _use_readout = True


class _HebbSelectiveBase(SelectiveDMPSNN):
    _use_readout = False

    def __init__(self, rank: int = 16, **kw):
        self._rank = int(rank)
        super().__init__(**kw)

    def _make_cell(self, in_f, h):
        return _LateralSelectiveCell(in_f, h, self._mem_dim, self.n_steps, self._mem_theta,
                                     self._tau, gate_mode=self.gate_mode,
                                     rank=self._rank, use_readout=self._use_readout)

    def dense_extra_per_step(self) -> float:
        base = super().dense_extra_per_step()
        return base + float(sum(layer.lateral.extra_macs_per_step() for layer in self.layers))


@register("hebb_seldmp_fast")
class HebbSelectiveFast(_HebbSelectiveBase):
    """Selective-DMP + lateral folded into the fast LIF branch (no readout)."""
    _use_readout = False


@register("hebb_seldmp_branch")
class HebbSelectiveBranch(_HebbSelectiveBase):
    """Selective-DMP + lateral as a dedicated third pathway (own readout)."""
    _use_readout = True
