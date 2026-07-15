from __future__ import annotations

from typing import Dict

import torch

from dmpsnn.metrics.timing import measure_inference_latency


@torch.no_grad()
def evaluate_accuracy(model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


def full_evaluate(model, loader, device) -> Dict[str, float]:
    """Accuracy + compute proxies (spikes, SynOps, dense MACs) + latency."""
    acc = evaluate_accuracy(model, loader, device)

    # one forward pass to populate the model's op counters
    model.eval()
    x, _ = next(iter(loader))
    with torch.no_grad():
        model(x.to(device))
    ops = model.op_stats()

    lat = measure_inference_latency(model, loader, device)
    return dict(accuracy=acc, **ops, **lat)
