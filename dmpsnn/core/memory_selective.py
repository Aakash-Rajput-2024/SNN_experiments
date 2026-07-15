"""Selective (input-gated) Legendre Memory Unit — recurrent form.

This is the *selective write, frozen read* variant of the DMP-SNN slow memory.
The Legendre state-space (``A_bar, B_bar``) is still FROZEN — it keeps the exact
retention geometry (spectral radius ~= 1) that gives DMP-SNN its stable long
memory. What becomes input-dependent is the *write*: a content gate ``g`` scales
how strongly each step's drive is committed to memory.

    m[k] = A_bar @ m[k-1] + (g[k] ⊙ B_bar) * u[k]

* scalar gate  (``g`` of shape (B, T, 1))  → literally DMP with a per-step write
  intensity. This case is LTI in the *gated drive* ``g*u``, so the model can (and
  by default does) skip this module and reuse the parallel FFT memory instead.
* per-dim gate (``g`` of shape (B, T, d)) → an input-dependent ``B_bar`` (a
  different write pattern per step). No longer LTI → needs this sequential scan.

The matrices are built with ``memory_fft._state_space_matrices`` (scipy ZOH) so
the frozen buffers are numerically identical to those used by ``LMUFFTMemory`` —
this lets the two implementations be cross-checked exactly in the tests.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dmpsnn.core.memory_fft import _state_space_matrices


class SelectiveLMUMemory(nn.Module):
    """Layer-shared LMU with an input-dependent write gate. State ``m`` is (B, d).

    ``forward(u, g)`` takes a scalar drive ``u`` of shape ``(B, T, 1)`` and a gate
    ``g`` of shape ``(B, T, 1)`` (scalar) or ``(B, T, d)`` (per-dim), and returns
    the memory trace ``m`` of shape ``(B, T, d)``.
    """

    def __init__(self, memory_size: int = 100, theta: float = 300.0) -> None:
        super().__init__()
        self.d = int(memory_size)
        self.theta = float(theta)
        A, B = _state_space_matrices(self.d, self.theta)  # (d, d), (d, 1) float32
        self.register_buffer("Abar", A)                   # (d, d) frozen
        self.register_buffer("Bbar", B.view(-1))          # (d,)   frozen

    def reset(self, batch: int, device, dtype) -> torch.Tensor:
        return torch.zeros(batch, self.d, device=device, dtype=dtype)

    def forward(self, u: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """u: (B, T, 1) drive; g: (B, T, 1) or (B, T, d) gate -> m: (B, T, d)."""
        # Gated, B_bar-scaled write, precomputed for the whole sequence: because
        # the gate depends only on the input (not on m), there is no state
        # dependency here — only the A_bar recurrence below is sequential.
        v = (g * u) * self.Bbar.view(1, 1, -1)            # (B, T, d) via broadcast
        m = self.reset(u.shape[0], u.device, u.dtype)
        out = []
        for vt in v.unbind(1):                            # the only sequential part
            m = m @ self.Abar.t() + vt                    # (B, d) @ (d, d) + (B, d)
            out.append(m)
        return torch.stack(out, dim=1)                    # (B, T, d)
