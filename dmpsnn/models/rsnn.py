"""RSNN — recurrent spiking network.

Adds within-layer recurrent connections (O(N^2) weights). The recurrence is
genuinely sequential (spikes feed back), but the input projection W_x(x) is
precomputed for the whole sequence so only the light recurrent update loops.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dmpsnn.core import spike_fn
from dmpsnn.models import register
from dmpsnn.models.base import SeqSNN


class RSNNLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, tau: float, threshold: float) -> None:
        super().__init__()
        self.W_x = nn.Linear(in_f, out_f)
        self.W_r = nn.Linear(out_f, out_f, bias=False)
        self.out_f = out_f
        self.beta = 1.0 - 1.0 / tau
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        xin = self.W_x(x)                       # (B,T,H) precomputed
        v = torch.zeros(B, self.out_f, device=x.device, dtype=x.dtype)
        prev = torch.zeros_like(v)
        out = []
        for t in range(T):
            v = self.beta * v + xin[:, t, :] + self.W_r(prev)
            sp = spike_fn(v - self.threshold, 2.0)
            v = v - sp.detach() * self.threshold
            prev = sp
            out.append(sp)
        return torch.stack(out, dim=1)          # (B,T,H)


@register("rsnn")
class RSNN(SeqSNN):
    def _build_layers(self) -> list:
        return [RSNNLayer(i, o, self.tau, self.threshold) for i, o in self.io_dims()]

    def dense_extra_per_step(self) -> float:
        return float(sum(o * o for _, o in self.io_dims()))

    def syn_extra(self) -> float:
        return float(sum(self._last_spikes[li] * o for li, (_, o) in enumerate(self.io_dims())))
