"""Dataset factory.

Available: psmnist, smnist (torchvision, run out of the box), and shd, ssc
(neuromorphic audio, need `pip install tonic`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from torch.utils.data import DataLoader


@dataclass
class DatasetMeta:
    name: str
    input_size: int
    n_steps: int
    num_classes: int


def get_dataset(dcfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DatasetMeta]:
    name = dcfg["name"].lower()
    if name in ("psmnist", "smnist"):
        from dmpsnn.data.sequential_mnist import get_sequential_mnist

        return get_sequential_mnist(dcfg, permute=(name == "psmnist"))
    if name in ("shd", "ssc"):
        from dmpsnn.data.neuromorphic import get_neuromorphic

        return get_neuromorphic(dcfg)
    if name == "assoc_recall":
        from dmpsnn.data.assoc_recall import get_assoc_recall

        return get_assoc_recall(dcfg)
    if name == "temporal_order":
        from dmpsnn.data.temporal_order import get_temporal_order

        return get_temporal_order(dcfg)
    if name == "delayed_pair":
        from dmpsnn.data.delayed_pair import get_delayed_pair

        return get_delayed_pair(dcfg)
    raise KeyError(f"unknown dataset '{name}'")


__all__ = ["get_dataset", "DatasetMeta"]
