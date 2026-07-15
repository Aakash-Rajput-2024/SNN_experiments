"""Leaky integrate-and-fire (LIF) neuron and a non-spiking leaky readout head.

Discrete-time LIF (matches Eq. 1 of the paper):

    u[k] = beta * u[k-1] + I[k]
    s[k] = 1 if u[k] > threshold else 0
    reset: u <- u - s*threshold   (soft/"subtract")  or  u <- u*(1-s) (hard)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from dmpsnn.core.surrogate import spike_fn


class LIFCell(nn.Module):
    """A stateless-by-call LIF neuron: ``forward(current, u) -> (spike, u_next)``.

    The membrane state ``u`` is passed in and out so the owning layer controls
    reset/allocation. ``beta`` (the leak) may be a fixed constant or learnable.
    """

    def __init__(
        self,
        beta: float = 0.9,
        threshold: float = 1.0,
        alpha: float = 2.0,
        reset: str = "subtract",
        learn_beta: bool = False,
        detach_reset: bool = False,
    ) -> None:
        super().__init__()
        assert reset in ("subtract", "zero")
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.reset = reset
        self.learn_beta = learn_beta
        self.detach_reset = detach_reset
        if learn_beta:
            beta = min(max(beta, 1e-3), 1 - 1e-3)
            self.beta_logit = nn.Parameter(torch.tensor(math.log(beta / (1 - beta))))
        else:
            self.register_buffer("beta_const", torch.tensor(float(beta)))

    @property
    def beta(self) -> torch.Tensor:
        return torch.sigmoid(self.beta_logit) if self.learn_beta else self.beta_const

    def forward(self, current: torch.Tensor, u: torch.Tensor):
        u = self.beta * u + current
        spike = spike_fn(u - self.threshold, self.alpha)
        sp = spike.detach() if self.detach_reset else spike
        if self.reset == "subtract":
            u = u - sp * self.threshold
        else:
            u = u * (1.0 - sp)
        return spike, u


class LeakyReadout(nn.Module):
    """Non-spiking leaky integrator used as the output head.

    Accumulates class evidence over time: ``r[k] = beta * r[k-1] + W s[k]``.
    The final membrane ``r[T]`` is used as logits (as in the paper, which reads
    out the membrane potential of the last layer).
    """

    def __init__(self, in_features: int, num_classes: int, beta: float = 0.9) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
        self.register_buffer("beta", torch.tensor(float(beta)))

    def reset(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.fc.out_features, device=device)

    def forward(self, s: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return self.beta * r + self.fc(s)


def multi_step_lif(
    x: torch.Tensor,
    tau: float = 2.0,
    threshold: float = 1.0,
    detach_reset: bool = True,
    alpha: float = 2.0,
) -> torch.Tensor:
    """Process a full (B, T, H) tensor through LIF, matching spikingjelly's
    ``MultiStepLIFNode(tau=tau, detach_reset=True)``.

    ``beta = 1 - 1/tau``  (tau=2.0 → beta=0.5).
    """
    beta = 1.0 - 1.0 / tau
    xs = x.unbind(1)                       # T views — avoids per-step slicing
    v = torch.zeros_like(xs[0])
    spikes = []
    for xt in xs:
        v = beta * v + xt
        sp = spike_fn(v - threshold, alpha)
        v = v - (sp.detach() if detach_reset else sp) * threshold
        spikes.append(sp)
    return torch.stack(spikes, dim=1)      # (B, T, H)


def multi_step_alif(
    x: torch.Tensor,
    gamma: torch.Tensor,
    rho: torch.Tensor,
    tau: float = 2.0,
    threshold: float = 1.0,
    detach_reset: bool = True,
    alpha: float = 2.0,
) -> torch.Tensor:
    """Adaptive LIF (spike-frequency adaptation) over a full (B, T, H) tensor.

    Identical to :func:`multi_step_lif` but each neuron carries a slow
    adaptation trace ``a`` that raises its own firing threshold after it spikes
    (Bellec et al. 2018, LSNN)::

        a[k] = rho * a[k-1] + s[k-1]                 # per-neuron, spike-driven
        v[k] = beta * v[k-1] + x[k]
        s[k] = H(v[k] - (threshold + gamma * a[k]))  # adaptive threshold
        v[k] = v[k] - s[k] * threshold               # reset at the base threshold

    This gives the *fast* path a cheap O(H)/step memory of its own recent firing
    without any recurrent weight matrix — spike-driven, so it is neuromorphic-
    native. ``gamma`` (per-neuron, shape ``(H,)``) is the adaptation strength and
    ``rho`` (scalar in (0,1)) the adaptation-trace decay. With ``gamma == 0`` the
    effective threshold is constant and this reduces **exactly** to
    :func:`multi_step_lif`, so a DMP-SNN checkpoint reduces to this model bit-for-bit.
    """
    beta = 1.0 - 1.0 / tau
    xs = x.unbind(1)                       # T views
    v = torch.zeros_like(xs[0])
    a = torch.zeros_like(xs[0])            # adaptation trace (B, H)
    spikes = []
    for xt in xs:
        v = beta * v + xt
        sp = spike_fn(v - (threshold + gamma * a), alpha)
        hard_sp = sp.detach() if detach_reset else sp
        v = v - hard_sp * threshold
        a = rho * a + hard_sp             # advance the trace with the (detached) spike
        spikes.append(sp)
    return torch.stack(spikes, dim=1)      # (B, T, H)
