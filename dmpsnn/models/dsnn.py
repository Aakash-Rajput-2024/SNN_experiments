"""DSNN — delay-based spiking network.

Learnable axonal delays, implemented as a causal depthwise conv1d over time:
each output neuron mixes a short buffer of past currents with a softmax weighting
over ``max_delay`` taps. Vectorized (one conv1d) instead of a per-step einsum, so
it is as fast as the other sequence-parallel baselines.

NOTE: faithful-in-spirit simplification (per-neuron soft delay on the
postsynaptic current, not per-synapse delay on presynaptic spikes).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dmpsnn.core import multi_step_lif
from dmpsnn.models import register
from dmpsnn.models.base import SeqSNN


class DSNNLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, tau: float, threshold: float, max_delay: int = 16) -> None:
        super().__init__()
        self.W_x = nn.Linear(in_f, out_f)
        self.k = int(max_delay)
        self.delay = nn.Parameter(torch.zeros(out_f, self.k))  # softmax over taps, tap0=current
        self.out_f = out_f
        self.tau = tau
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cur = self.W_x(x)                          # (B,T,H)
        inp = F.pad(cur.transpose(1, 2), (self.k - 1, 0))   # (B,H,T+k-1) causal left-pad
        w = torch.softmax(self.delay, dim=1).flip(1).unsqueeze(1)  # (H,1,k), tap0 at current
        eff = F.conv1d(inp, w, groups=self.out_f).transpose(1, 2)  # (B,T,H)
        return multi_step_lif(eff, tau=self.tau, threshold=self.threshold)


@register("dsnn")
class DSNN(SeqSNN):
    def __init__(self, max_delay: int = 16, **kw):
        self._max_delay = int(max_delay)
        super().__init__(**kw)

    def _build_layers(self) -> list:
        return [DSNNLayer(i, o, self.tau, self.threshold, self._max_delay)
                for i, o in self.io_dims()]

    def dense_extra_per_step(self) -> float:
        return float(sum(o * self._max_delay for _, o in self.io_dims()))

    def syn_extra(self) -> float:
        return self.dense_extra_per_step() * self.n_steps
