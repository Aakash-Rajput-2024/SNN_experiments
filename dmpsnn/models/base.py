"""Shared base for the sequence-parallel baselines (FSNN / RSNN / DSNN).

Matches the DMP-SNN infrastructure so comparisons are fair: same LIF neuron
(tau-based, detach-reset, ATan surrogate), trunc_normal init, and mean-over-time
dense readout. Each layer maps (B, T, C_in) -> (B, T, H) spikes.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_


class SeqSNN(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_sizes,
        num_classes: int,
        n_steps: int,
        tau: float = 2.0,
        threshold: float = 1.0,
        init_std: float = 0.02,
        dropout: float = 0.0,
        **_extra,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_sizes = list(hidden_sizes)
        self.num_classes = int(num_classes)
        self.n_steps = int(n_steps)
        self.tau = float(tau)
        self.threshold = float(threshold)
        self._init_std = float(init_std)

        self.layers = nn.ModuleList(self._build_layers())
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.dense = nn.Linear(self.hidden_sizes[-1], self.num_classes)
        self.apply(self._init_w)

        self._last_spikes: List[float] = [0.0] * len(self.hidden_sizes)
        self._input_events: float = 0.0

    def _build_layers(self) -> list:
        raise NotImplementedError

    def _init_w(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self._init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def io_dims(self) -> List[Tuple[int, int]]:
        dims = [self.input_size] + self.hidden_sizes
        return [(dims[i], dims[i + 1]) for i in range(len(self.hidden_sizes))]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        self._input_events = float((x != 0).sum().detach() / b)
        for i, layer in enumerate(self.layers):
            x = layer(x)                                   # (B, T, H)
            self._last_spikes[i] = float(x.detach().sum() / b)
            if i == 0 and len(self.layers) > 1:
                x = self.drop(x)
        return self.dense(x).mean(dim=1)                   # (B, num_classes)

    # ---- op accounting (overridable) ----
    def dense_extra_per_step(self) -> float:
        return 0.0

    def syn_extra(self) -> float:
        return 0.0

    def op_stats(self) -> Dict[str, float]:
        io = self.io_dims()
        t = self.n_steps
        dense = sum(i * o for i, o in io) * t + self.dense_extra_per_step() * t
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


BaseSNN = SeqSNN  # backwards-compatible alias
