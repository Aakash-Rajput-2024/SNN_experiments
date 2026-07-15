"""Surrogate-gradient spike function.

The forward pass is the exact Heaviside step (a binary spike). The backward pass
substitutes the derivative of a smooth surrogate so gradients can flow — this is
the standard trick that makes deep SNNs trainable with backprop-through-time.

We use the "fast sigmoid" / SuperSpike surrogate (Zenke & Ganguli, 2018):

    forward:   s = 1 if x >= 0 else 0            (x = u - threshold)
    backward:  ds/dx ~= 1 / (1 + alpha*|x|)^2    (a finite bump around x = 0)
"""
from __future__ import annotations

import torch


class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        surrogate = 1.0 / (1.0 + alpha * x.abs()) ** 2
        return grad_output * surrogate, None


def spike_fn(x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """Emit spikes for ``x = (u - threshold) >= 0`` with a surrogate backward pass."""
    return SurrogateSpike.apply(x, alpha)
