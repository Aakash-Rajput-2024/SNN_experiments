from __future__ import annotations

import time
from typing import Dict

import torch

from dmpsnn.utils.device import sync_device


@torch.no_grad()
def measure_inference_latency(
    model, loader, device, n_batches: int = 5, warmup: int = 2
) -> Dict[str, float]:
    """Wall-clock inference latency and throughput, with proper device sync."""
    model.eval()

    def batches():
        it = iter(loader)
        while True:
            try:
                yield next(it)
            except StopIteration:
                it = iter(loader)
                yield next(it)

    gen = batches()
    for _ in range(warmup):
        x, _ = next(gen)
        model(x.to(device))
    sync_device(device)

    n_samples = 0
    t0 = time.perf_counter()
    for _ in range(n_batches):
        x, _ = next(gen)
        x = x.to(device)
        model(x)
        n_samples += x.size(0)
    sync_device(device)
    elapsed = time.perf_counter() - t0

    return dict(
        latency_ms_per_sample=1000.0 * elapsed / max(1, n_samples),
        throughput_sps=n_samples / elapsed if elapsed > 0 else 0.0,
    )
