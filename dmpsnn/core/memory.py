"""Legendre Memory Unit (LMU) slow-memory pathway.

This is the compact, linear, *frozen* state-space that gives the DMP-SNN its
long-range memory. A layer keeps a low-dimensional state ``m`` in R^d that
summarizes recent activity onto the first ``d`` Legendre polynomials over a
sliding window of length ``theta``:

    m[k] = A_bar @ m[k-1] + B_bar * x[k]

``A_bar, B_bar`` are derived in closed form (Voelker et al., 2019) and are NOT
trained — they are registered as buffers. Only how the memory is *driven*
(W_x, upstream) and *read* (W_m, downstream) is learned.

Continuous system (paper Eq. 5), scaled by 1/theta, then ZOH-discretized (dt=1):

    A[i,j] = (2i+1) * (-1        if i <  j
                       (-1)^(i-j+1) if i >= j)
    B[i]   = (2i+1) * (-1)^i
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def build_lmu_matrices(d: int, theta: float):
    """Return discretized ``(A_bar (d,d), B_bar (d,1))`` float32 tensors."""
    A = np.zeros((d, d), dtype=np.float64)
    B = np.zeros((d, 1), dtype=np.float64)
    for i in range(d):
        B[i, 0] = (2 * i + 1) * ((-1) ** i)
        for j in range(d):
            A[i, j] = (2 * i + 1) * (-1 if i < j else (-1) ** (i - j + 1))

    # Continuous-time dynamics are (1/theta) * (A m + B x); ZOH with dt = 1.
    Ac = torch.from_numpy(A / theta)
    Bc = torch.from_numpy(B / theta)
    Abar = torch.matrix_exp(Ac)
    eye = torch.eye(d, dtype=torch.float64)
    # B_bar = Ac^{-1} (A_bar - I) B_c
    Bbar = torch.linalg.solve(Ac, (Abar - eye)) @ Bc
    return Abar.to(torch.float32), Bbar.to(torch.float32)


class LMUMemory(nn.Module):
    """Layer-shared linear memory. State ``m`` has shape ``(batch, d)``.

    ``forward(x, m)`` takes a scalar drive ``x`` of shape ``(batch,)`` and the
    previous state, and returns the updated state.
    """

    def __init__(self, d: int = 8, theta: float = 100.0) -> None:
        super().__init__()
        self.d = int(d)
        self.theta = float(theta)
        Abar, Bbar = build_lmu_matrices(self.d, self.theta)
        self.register_buffer("Abar", Abar)          # (d, d) frozen
        self.register_buffer("Bbar", Bbar.view(-1))  # (d,)  frozen

    def reset(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.d, device=device)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        # m_next = m @ A_bar^T + outer(x, B_bar)
        return m @ self.Abar.t() + x.unsqueeze(-1) * self.Bbar.view(1, -1)
