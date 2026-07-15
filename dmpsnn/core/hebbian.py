"""Hebbian lateral pathways — "neurons that fire together wire together".

A *lateral* pathway couples neurons **within a layer** so that co-firing neurons
reinforce each other. Unlike the RSNN's static recurrent weight ``W_r`` (trained
once, then frozen), these couplings are **generated online from co-activation** —
a local Hebbian / fast-weight rule — so they can store a *novel* association seen
only at inference time. This is the second-order (pairwise) memory that DMP's
scalar Legendre slow-memory provably cannot represent.

Three lateral variants share one interface so a single scan loop drives them all:

    reset(B, device, dtype) -> state
    retrieve(state, s_prev)  -> I_lat   (B, H)   lateral current from past co-activity
    update(state, s_now)     -> state            Hebbian write of the new spike

- ``LowRankHebbLateral``  : rank-r factored fast weights (spiking linear attention).
    Memory O(B·r·H) — the scalable version that survives 784-step BPTT.
- ``FullHebbLateral``     : the literal N×N co-activation trace. Memory O(B·H²·T)
    under BPTT — use only on SHORT sequences (the assoc_recall demonstrator).
- ``RunningCovPrior``     : a persistent, centered running co-activation prior
    (BatchNorm-style buffer, updated across forward passes, frozen at inference).

Every variant has an ``eta`` gain initialised to ``eta_init``. Grafts pass
``eta_init=0`` so the lateral term is a no-op at start and the model reduces
*exactly* to its backbone; standalone models pass a small positive value.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dmpsnn.core.surrogate import spike_fn


class LowRankHebbLateral(nn.Module):
    """Rank-r Hebbian fast weights (a spiking, unnormalised linear-attention cell).

    State ``S`` has shape ``(B, r, H)``. With key feature ``phi(s)=elu(W_phi s)+1``:

        I_lat[k] = eta * readout( S[k-1]^T · phi(s[k-1]) )
        S[k]     = lam * S[k-1] + phi(s[k]) ⊗ s[k]

    ``readout`` is identity (fast-branch: the coupling *is* the recurrent synapse)
    or a learned ``Linear(H, H)`` (third-branch: a distinct associative pathway
    with its own capacity).
    """

    def __init__(self, hidden_size: int, rank: int = 16,
                 lam_init: float = 0.9, eta_init: float = 0.1,
                 use_readout: bool = False) -> None:
        super().__init__()
        self.H = int(hidden_size)
        self.r = int(rank)
        self.W_phi = nn.Linear(self.H, self.r, bias=False)
        # lam in (0,1) via sigmoid; store the logit so it stays bounded under training.
        lam_init = min(max(lam_init, 1e-3), 1 - 1e-3)
        self.lam_logit = nn.Parameter(torch.tensor(torch.logit(torch.tensor(lam_init)).item()))
        self.eta = nn.Parameter(torch.tensor(float(eta_init)))
        self.W_out = nn.Linear(self.H, self.H, bias=False) if use_readout else None
        if self.W_out is not None:
            nn.init.zeros_(self.W_out.weight)  # start as identity-free no-op; learns its readout

    @property
    def lam(self) -> torch.Tensor:
        return torch.sigmoid(self.lam_logit)

    def phi(self, s: torch.Tensor) -> torch.Tensor:
        return F.elu(self.W_phi(s)) + 1.0                    # (B, r), strictly positive

    def reset(self, batch: int, device, dtype) -> torch.Tensor:
        return torch.zeros(batch, self.r, self.H, device=device, dtype=dtype)

    def retrieve(self, S: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        key = self.phi(s_prev)                               # (B, r)
        out = torch.einsum("br,brh->bh", key, S)             # (B, H)
        if self.W_out is not None:
            out = self.W_out(out)
        return self.eta * out

    def update(self, S: torch.Tensor, s_now: torch.Tensor) -> torch.Tensor:
        val = self.phi(s_now)                                # (B, r)
        outer = torch.einsum("br,bh->brh", val, s_now)       # (B, r, H)
        return self.lam * S + outer

    def extra_macs_per_step(self) -> float:
        # W_phi (H*r) applied twice + einsums (2*r*H) + optional readout (H*H)
        m = 2 * self.H * self.r + 2 * self.r * self.H
        if self.W_out is not None:
            m += self.H * self.H
        return float(m)


class FullHebbLateral(nn.Module):
    """The literal N×N co-activation trace ``C[k]=lam*C[k-1]+s⊗s``; retrieval ``eta*C·s``.

    This is the direct "fire together, wire together" mechanism, but its BPTT
    memory is ``B·H²·T`` — only viable on SHORT sequences (assoc_recall).
    """

    def __init__(self, hidden_size: int, lam_init: float = 0.9, eta_init: float = 0.1) -> None:
        super().__init__()
        self.H = int(hidden_size)
        lam_init = min(max(lam_init, 1e-3), 1 - 1e-3)
        self.lam_logit = nn.Parameter(torch.tensor(torch.logit(torch.tensor(lam_init)).item()))
        self.eta = nn.Parameter(torch.tensor(float(eta_init)))

    @property
    def lam(self) -> torch.Tensor:
        return torch.sigmoid(self.lam_logit)

    def reset(self, batch: int, device, dtype) -> torch.Tensor:
        return torch.zeros(batch, self.H, self.H, device=device, dtype=dtype)

    def retrieve(self, C: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        out = torch.bmm(C, s_prev.unsqueeze(-1)).squeeze(-1)  # (B, H)
        return self.eta * out

    def update(self, C: torch.Tensor, s_now: torch.Tensor) -> torch.Tensor:
        outer = torch.bmm(s_now.unsqueeze(-1), s_now.unsqueeze(1))  # (B, H, H)
        return self.lam * C + outer

    def extra_macs_per_step(self) -> float:
        return float(2 * self.H * self.H)                    # retrieve + update


class RunningCovPrior(nn.Module):
    """Persistent, centered running co-activation prior (a connectivity prior).

    A ``register_buffer`` co-activation matrix accumulated across forward passes
    (BatchNorm-style), used as a *fixed* lateral bias at inference:

        Ĉ = cov_run - mean_run ⊗ mean_run           (centered → real co-activation,
                                                      not a firing-rate popularity bias)
        I_lat[k] = eta * sign * (Ĉ_normalised · s_prev)

    ``sign=-1`` gives an anti-Hebbian (decorrelating) prior. Ĉ is normalised by its
    magnitude and eta is small to avoid runaway synchrony. The buffers update only
    in training via ``observe`` (no grad); frozen for eval.
    """

    def __init__(self, hidden_size: int, eta_init: float = 0.05,
                 momentum: float = 0.05, sign: float = 1.0) -> None:
        super().__init__()
        self.H = int(hidden_size)
        self.momentum = float(momentum)
        self.sign = float(sign)
        self.eta = nn.Parameter(torch.tensor(float(eta_init)))
        self.register_buffer("cov_run", torch.zeros(self.H, self.H))
        self.register_buffer("mean_run", torch.zeros(self.H))
        self.register_buffer("seen", torch.zeros(()))

    def reset(self, batch: int, device, dtype):
        return None  # stateless in the loop; the prior lives in buffers

    def _chat(self) -> torch.Tensor:
        C = self.cov_run - torch.outer(self.mean_run, self.mean_run)
        C = C - torch.diag(torch.diagonal(C))                # drop self-coupling
        scale = C.abs().mean() + 1e-6
        return self.sign * C / scale

    def retrieve(self, state, s_prev: torch.Tensor) -> torch.Tensor:
        return self.eta * F.linear(s_prev, self._chat())     # (B,H) @ Ĉ^T

    def update(self, state, s_now):
        return state                                         # buffer update is per-forward

    @torch.no_grad()
    def observe(self, spikes: torch.Tensor) -> None:
        """Update running co-activation from a full (B, T, H) spike tensor."""
        if not self.training:
            return
        s = spikes.reshape(-1, self.H)                       # (B*T, H)
        cov = (s.t() @ s) / s.shape[0]
        mean = s.mean(dim=0)
        m = self.momentum
        self.cov_run.mul_(1 - m).add_(cov, alpha=m)
        self.mean_run.mul_(1 - m).add_(mean, alpha=m)
        self.seen.add_(1.0)

    def extra_macs_per_step(self) -> float:
        return float(self.H * self.H)


def lif_lateral_scan(pre: torch.Tensor, lateral: nn.Module, tau: float = 2.0,
                     threshold: float = 1.0, alpha: float = 2.0,
                     detach_reset: bool = True) -> torch.Tensor:
    """LIF over a (B, T, H) input current with a lateral pathway folded into the loop.

    Identical to ``multi_step_lif`` when the lateral current is zero (e.g. eta=0),
    so any graft reduces exactly to its backbone at initialisation.
    """
    beta = 1.0 - 1.0 / tau
    xs = pre.unbind(1)
    v = torch.zeros_like(xs[0])
    s_prev = torch.zeros_like(xs[0])
    state = lateral.reset(xs[0].shape[0], pre.device, pre.dtype)
    spikes = []
    for xt in xs:
        i_lat = lateral.retrieve(state, s_prev)              # (B, H); 0 when eta=0
        v = beta * v + xt + i_lat
        sp = spike_fn(v - threshold, alpha)
        v = v - (sp.detach() if detach_reset else sp) * threshold
        state = lateral.update(state, sp)
        s_prev = sp
        spikes.append(sp)
    return torch.stack(spikes, dim=1)                        # (B, T, H)
