"""Standalone Hebbian co-activation SNNs — the mechanism + its ablation controls.

All are FSNN/RSNN-style stacks (subclass ``SeqSNN``) with a lateral pathway folded
into the per-timestep LIF loop:

    lowrank_hebb_snn : rank-r Hebbian fast weights  (the scalable headline mechanism)
    fasthebb_snn     : the literal N×N co-activation trace (short-sequence demonstrator)
    hebb_snn         : static recurrent W_r + Hebbian lateral (differentiable plasticity;
                       eta=0 → RSNN, W_r=0 → fasthebb — the ablation control)
    hebb_prior_snn   : persistent running co-activation prior ("generally fire together")

See ``dmpsnn/core/hebbian.py`` for the lateral cells and the ``lif_lateral_scan`` loop.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dmpsnn.core import (FullHebbLateral, LowRankHebbLateral, RunningCovPrior,
                         lif_lateral_scan, spike_fn)
from dmpsnn.models import register
from dmpsnn.models.base import SeqSNN


class _HebbLayer(nn.Module):
    """W_x feedforward + a lateral pathway; optional static recurrence / prior-observe."""

    def __init__(self, in_f: int, out_f: int, tau: float, threshold: float,
                 lateral: nn.Module, recurrent: bool = False, observe: bool = False) -> None:
        super().__init__()
        self.W_x = nn.Linear(in_f, out_f)
        self.W_r = nn.Linear(out_f, out_f, bias=False) if recurrent else None
        self.lateral = lateral
        self._observe = observe
        self.tau = float(tau)
        self.threshold = float(threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xin = self.W_x(x)                                   # (B,T,H)
        if self.W_r is None:
            spikes = lif_lateral_scan(xin, self.lateral, tau=self.tau, threshold=self.threshold)
        else:
            spikes = self._scan_recurrent(xin)
        if self._observe:
            self.lateral.observe(spikes)
        return spikes

    def _scan_recurrent(self, xin: torch.Tensor) -> torch.Tensor:
        beta = 1.0 - 1.0 / self.tau
        xs = xin.unbind(1)
        v = torch.zeros_like(xs[0])
        s_prev = torch.zeros_like(xs[0])
        state = self.lateral.reset(xs[0].shape[0], xin.device, xin.dtype)
        out = []
        for xt in xs:
            i_lat = self.lateral.retrieve(state, s_prev)
            v = beta * v + xt + self.W_r(s_prev) + i_lat
            sp = spike_fn(v - self.threshold, 2.0)
            v = v - sp.detach() * self.threshold
            state = self.lateral.update(state, sp)
            s_prev = sp
            out.append(sp)
        return torch.stack(out, dim=1)


class _HebbBase(SeqSNN):
    """Shared op-accounting for lateral models (mirrors RSNN's spike-gated extra cost)."""

    def _laterals(self):
        return [layer.lateral for layer in self.layers]

    def dense_extra_per_step(self) -> float:
        extra = sum(l.extra_macs_per_step() for l in self._laterals())
        # static recurrence, if present, adds o^2 per step
        extra += sum(o * o for layer, (_, o) in zip(self.layers, self.io_dims())
                     if layer.W_r is not None)
        return float(extra)

    def syn_extra(self) -> float:
        return float(sum(self._last_spikes[li] * o for li, (_, o) in enumerate(self.io_dims())))


@register("lowrank_hebb_snn")
class LowRankHebbSNN(_HebbBase):
    """Rank-r Hebbian fast-weight lateral pathway — the scalable standalone model."""

    def __init__(self, rank: int = 16, hebb_eta: float = 0.1, hebb_lam: float = 0.9, **kw):
        self._rank = int(rank)
        self._eta = float(hebb_eta)
        self._lam = float(hebb_lam)
        super().__init__(**kw)

    def _build_layers(self):
        return [_HebbLayer(i, o, self.tau, self.threshold,
                           LowRankHebbLateral(o, self._rank, self._lam, self._eta))
                for i, o in self.io_dims()]


@register("fasthebb_snn")
class FastHebbSNN(_HebbBase):
    """Full N×N Hebbian co-activation trace. SHORT sequences only (B·H²·T BPTT)."""

    def __init__(self, hebb_eta: float = 0.1, hebb_lam: float = 0.9, **kw):
        self._eta = float(hebb_eta)
        self._lam = float(hebb_lam)
        super().__init__(**kw)

    def _build_layers(self):
        return [_HebbLayer(i, o, self.tau, self.threshold,
                           FullHebbLateral(o, self._lam, self._eta))
                for i, o in self.io_dims()]


@register("hebb_snn")
class HebbSNN(_HebbBase):
    """Static recurrent W_r + Hebbian lateral — the differentiable-plasticity control."""

    def __init__(self, rank: int = 16, hebb_eta: float = 0.1, hebb_lam: float = 0.9, **kw):
        self._rank = int(rank)
        self._eta = float(hebb_eta)
        self._lam = float(hebb_lam)
        super().__init__(**kw)

    def _build_layers(self):
        return [_HebbLayer(i, o, self.tau, self.threshold,
                           LowRankHebbLateral(o, self._rank, self._lam, self._eta),
                           recurrent=True)
                for i, o in self.io_dims()]


@register("hebb_prior_snn")
class HebbPriorSNN(_HebbBase):
    """Persistent centered running co-activation prior ("generally fire together")."""

    def __init__(self, hebb_eta: float = 0.05, prior_momentum: float = 0.05,
                 prior_sign: float = 1.0, **kw):
        self._eta = float(hebb_eta)
        self._momentum = float(prior_momentum)
        self._sign = float(prior_sign)
        super().__init__(**kw)

    def _build_layers(self):
        return [_HebbLayer(i, o, self.tau, self.threshold,
                           RunningCovPrior(o, self._eta, self._momentum, self._sign),
                           observe=True)
                for i, o in self.io_dims()]
