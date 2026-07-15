"""DMP-SNN — dual memory pathway (the paper's model).

Matches the official implementation from Sun et al., NMI 2026:
https://github.com/.../Dual_memory_pathways

Architecture per layer (SpikingLMUFFTCell):
    u[k]   = ReLU(W_u(x[k]))                        # scalar drive to memory
    m[0..T]= FFT-convolve(u, impulse_response(A,B))  # slow linear LMU memory (parallel)
    pre[k] = W_x(x[k]) + W_m(m[k])                  # combine fast + slow paths
    spike[k] = LIF(pre[k])                           # spiking nonlinearity (tau=2.0)

Readout:  mean-over-time of dense(spikes)  (NOT leaky integrator)

Key hyperparameters from paper's PS-MNIST code:
    hidden_size=200, 2 layers, mem_dim=100, theta=300, tau=2.0 (beta=0.5),
    trunc_normal_(std=0.02), dropout=0.0 (PS-MNIST), lr=0.005, 50 epochs
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_

from dmpsnn.core import LMUFFTMemory, multi_step_lif
from dmpsnn.models import register


class SpikingLMUFFTCell(nn.Module):
    """One DMP layer: ReLU-driven FFT-LMU memory + fast feedforward + LIF spike."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        memory_size: int,
        seq_len: int,
        theta: float,
        tau: float = 2.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.memory_size = memory_size

        # Input → scalar memory drive (paper: W_u)
        self.W_u = nn.Linear(input_size, 1)
        self.f_u = nn.ReLU()

        # Fast feedforward path (paper: W_x)
        self.W_x = nn.Linear(input_size, hidden_size)

        # Memory readout (paper: self.weight)
        self.weight = nn.Linear(memory_size, hidden_size)

        # FFT-based frozen LMU memory
        self.memory = LMUFFTMemory(memory_size, seq_len, theta)

        # LIF parameters
        self.tau = float(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) → spikes: (B, T, hidden_size)."""
        # ---- slow memory path via FFT ----
        u = self.f_u(self.W_u(x))              # (B, T, 1)
        m = self.memory(u)                     # (B, T, d)

        # ---- combine fast + slow ----
        pre = self.W_x(x) + self.weight(m)     # (B, T, H)

        # ---- LIF spiking (tau=2.0, detach_reset=True) ----
        spikes = multi_step_lif(pre, tau=self.tau, detach_reset=True)
        return spikes


@register("dmp_snn")
class DMPSNN(nn.Module):
    """Paper-matching DMP-SNN: 2-layer SpikingLMUFFTCell + mean-over-time readout."""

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
        # swallow baseline-only kwargs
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

        # Bookkeeping for op_stats (populated by forward)
        self._last_spikes: List[float] = [0.0] * len(self.hidden_sizes)
        self._input_events: float = 0.0

    def _make_cell(self, in_f: int, h: int) -> nn.Module:
        return SpikingLMUFFTCell(in_f, h, self._mem_dim, self.n_steps, self._mem_theta, self._tau)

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
            # Apply dropout after first layer (paper: SHD uses it, PS-MNIST does not)
            if i == 0 and len(self.layers) > 1:
                x = self.dropout(x)

        self._input_events = float(input_events.detach())

        # Mean-over-time readout (paper: x.mean(dim=1))
        logits = self.dense(x)                 # (B, T, C)
        return logits.mean(dim=1)              # (B, C)

    # ---- op accounting (for evaluation) ----
    def dense_extra_per_step(self) -> float:
        return float(sum(
            i * 1 + self._mem_dim * self._mem_dim + self._mem_dim * o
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
