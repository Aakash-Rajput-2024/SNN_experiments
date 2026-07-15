"""FSNN — vanilla feedforward spiking network (the paper's weak baseline).

Memory = the LIF leak only. Each layer: Linear -> LIF over the whole sequence.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dmpsnn.core import multi_step_lif
from dmpsnn.models import register
from dmpsnn.models.base import SeqSNN


class FSNNLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, tau: float, threshold: float) -> None:
        super().__init__()
        self.W_x = nn.Linear(in_f, out_f)
        self.tau = tau
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,T,C) -> (B,T,H)
        return multi_step_lif(self.W_x(x), tau=self.tau, threshold=self.threshold)


@register("fsnn")
class FSNN(SeqSNN):
    def _build_layers(self) -> list:
        layers = []
        for in_f, out_f in self.io_dims():
            layers.append(FSNNLayer(in_f, out_f, self.tau, self.threshold))
        return layers
