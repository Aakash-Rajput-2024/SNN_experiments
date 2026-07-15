from __future__ import annotations

import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Pick a compute device. ``prefer`` in {auto, mps, cuda, cpu}."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Block until all queued kernels finish — required for honest timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
