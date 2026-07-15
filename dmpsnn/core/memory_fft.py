"""FFT-based Legendre Memory Unit (LMU) — matches the paper's implementation.

Uses ``scipy.signal.cont2discrete`` with ZOH for exact numerical parity with
the paper's ``stateSpaceMatrices``, then precomputes the impulse response H
and convolves via FFT for O(d·T·log T) parallel memory update.

Reference: Voelker et al., "Legendre Memory Units", NeurIPS 2019.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import cont2discrete


def _state_space_matrices(memory_size: int, theta: float):
    """Build discretized (A, B) using scipy — identical to the paper code."""
    Q = np.arange(memory_size, dtype=np.float64).reshape(-1, 1)
    R = (2 * Q + 1) / theta
    i, j = np.meshgrid(Q, Q, indexing="ij")
    A = R * np.where(i < j, -1, (-1.0) ** (i - j + 1))
    B = R * ((-1.0) ** Q)
    C = np.ones((1, memory_size))
    D = np.zeros((1,))
    A, B, C, D, _dt = cont2discrete(
        system=(A, B, C, D), dt=1.0, method="zoh"
    )
    return torch.from_numpy(A).float(), torch.from_numpy(B).float()


def _impulse_response(A: torch.Tensor, B: torch.Tensor, seq_len: int):
    """Precompute H[k] = A^k @ B for k=0..seq_len-1, then FFT."""
    d = A.shape[0]
    H = []
    A_i = torch.eye(d)
    for _ in range(seq_len):
        H.append(A_i @ B)          # (d, 1)
        A_i = A @ A_i
    H = torch.cat(H, dim=-1)       # (d, seq_len)
    fft_H = torch.fft.rfft(H, n=2 * seq_len, dim=-1)  # (d, seq_len+1)
    return H, fft_H


class LMUFFTMemory(nn.Module):
    """FFT-based LMU that processes an entire sequence in parallel.

    ``forward(u)`` takes a drive signal ``u`` of shape ``(B, T, 1)`` and
    returns the memory trace ``m`` of shape ``(B, T, d)``.
    """

    def __init__(self, memory_size: int, seq_len: int, theta: float) -> None:
        super().__init__()
        self.memory_size = int(memory_size)
        self.seq_len = int(seq_len)
        self.theta = float(theta)

        A, B = _state_space_matrices(self.memory_size, self.theta)
        self.register_buffer("A", A)
        self.register_buffer("B", B)

        H, fft_H = _impulse_response(A, B, self.seq_len)
        self.register_buffer("H", H)
        self.register_buffer("fft_H", fft_H)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (B, T, 1) → m: (B, T, d)."""
        B, T, _ = u.shape
        fft_input = u.permute(0, 2, 1)                      # (B, 1, T)
        fft_u = torch.fft.rfft(fft_input, n=2 * T, dim=-1)  # (B, 1, T+1)
        temp = fft_u * self.fft_H.unsqueeze(0)               # (B, d, T+1)
        m = torch.fft.irfft(temp, n=2 * T, dim=-1)           # (B, d, 2T)
        m = m[:, :, :T].permute(0, 2, 1).contiguous()        # (B, T, d)
        return m
