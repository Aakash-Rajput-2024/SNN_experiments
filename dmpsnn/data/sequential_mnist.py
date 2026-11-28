"""Sequential MNIST (S-MNIST) and Permuted Sequential MNIST (PS-MNIST).

Each 28x28 image is fed one pixel at a time as a length-784 sequence. PS-MNIST
applies a fixed random permutation to the pixel order, destroying spatial
locality so the task depends almost entirely on long-range temporal memory.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from dmpsnn.data import DatasetMeta


class _SequentialMNIST(Dataset):
    def __init__(self, base: Dataset, perm: torch.Tensor | None) -> None:
        self.base = base
        self.perm = perm

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]      # img: (1, 28, 28) in [0, 1]
        seq = img.view(-1, 1)            # (784, 1)
        if self.perm is not None:
            seq = seq[self.perm]
        return seq, label


def _has_mnist(root: str) -> bool:
    return os.path.isfile(os.path.join(root, "MNIST", "raw", "train-images-idx3-ubyte"))


def _subset(ds: Dataset, n: int | None, seed: int) -> Dataset:
    if not n or n >= len(ds):
        return ds
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    return Subset(ds, idx)


def get_sequential_mnist(
    dcfg: Dict[str, Any], permute: bool
) -> Tuple[DataLoader, DataLoader, DatasetMeta]:
    root = dcfg.get("data_root", "data")
    download = not _has_mnist(root)
    tf = transforms.ToTensor()
    base_train = datasets.MNIST(root, train=True, download=download, transform=tf)
    base_test = datasets.MNIST(root, train=False, download=download, transform=tf)

    perm = None
    if permute:
        g = torch.Generator().manual_seed(dcfg.get("perm_seed", 12345))
        perm = torch.randperm(784, generator=g)

    seed = dcfg.get("subset_seed", 1)
    train = _SequentialMNIST(_subset(base_train, dcfg.get("subset_train"), seed), perm)
    test = _SequentialMNIST(_subset(base_test, dcfg.get("subset_test"), seed + 1), perm)

    bs = dcfg.get("batch_size", 128)
    nw = dcfg.get("num_workers", 2)
    train_loader = DataLoader(train, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True)
    test_loader = DataLoader(test, batch_size=bs, shuffle=False, num_workers=nw)

    meta = DatasetMeta(
        name="psmnist" if permute else "smnist",
        input_size=1,
        n_steps=784,
        num_classes=10,
    )
    return train_loader, test_loader, meta
