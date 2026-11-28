"""Neuromorphic audio: Spiking Heidelberg Digits (SHD) and Spiking Speech
Commands (SSC). These are natively event-based (a silicon-cochlea model), so
there is no spike-encoding step — the data already is spikes.

Requires `tonic`:  pip install tonic

Events are binned into ``n_steps`` time frames over 700 channels, giving a
(n_steps, 700) input sequence per sample.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from torch.utils.data import DataLoader

from torch.utils.data import Dataset

from dmpsnn.data import DatasetMeta

_INSTALL = "SHD/SSC need tonic. Install with:  pip install tonic"


class _FloatCast(Dataset):
    """Cast a uint8-spike dataset to float on access (used when caching is off)."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x.float(), y


def get_neuromorphic(dcfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DatasetMeta]:
    try:
        import tonic
        import tonic.transforms as TT
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(_INSTALL) from e

    name = dcfg["name"].lower()
    root = dcfg.get("data_root", "data")
    n_steps = dcfg.get("n_steps") or 100
    num_classes = 20 if name == "shd" else 35

    sensor_size = (700, 1, 1)
    frame = TT.ToFrame(sensor_size=sensor_size, n_time_bins=n_steps)

    def to_seq(events):
        frames = frame(events)                      # (T, 1, 700)
        x = torch.from_numpy(frames).reshape(n_steps, 700)
        return (x > 0).to(torch.uint8)              # binary spikes as uint8 (4x smaller to cache)

    if name == "shd":
        train = tonic.datasets.SHD(save_to=root, train=True, transform=to_seq)
        test = tonic.datasets.SHD(save_to=root, train=False, transform=to_seq)
    else:
        train = tonic.datasets.SSC(save_to=root, split="train", transform=to_seq)
        test = tonic.datasets.SSC(save_to=root, split="test", transform=to_seq)

    # Cache the framed samples so tonic's (slow, ~300 ms/batch) event->frame binning
    # runs ONCE, not every epoch. uint8 on disk/RAM, cast to float on load. Essential
    # for SSC (75k samples): un-cached it is data-loading bound (~minutes/epoch).
    #   cache="memory"  -> RAM   (SHD ~0.55 GB uint8; fine)
    #   cache="disk"    -> disk  (SSC ~13 GB uint8; shared across all runs/seeds)
    cache = dcfg.get("cache")
    # tonic.DiskCachedDataset returns numpy arrays on read (it serializes to disk),
    # while MemoryCachedDataset hands back the original torch tensor. torch.as_tensor
    # handles both, so the same transform is safe for either cache backend.
    to_float = lambda x: torch.as_tensor(x).float()
    if cache == "memory":
        train = tonic.MemoryCachedDataset(train, transform=to_float)
        test = tonic.MemoryCachedDataset(test, transform=to_float)
    elif cache == "disk":
        cdir = dcfg.get("cache_dir", "data/cache")
        train = tonic.DiskCachedDataset(train, cache_path=f"{cdir}/{name}_train", transform=to_float)
        test = tonic.DiskCachedDataset(test, cache_path=f"{cdir}/{name}_test", transform=to_float)
    else:
        train = _FloatCast(train)                   # no cache: still cast uint8 -> float
        test = _FloatCast(test)

    bs = dcfg.get("batch_size", 128)
    nw = dcfg.get("num_workers", 2)
    train_loader = DataLoader(train, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True)
    test_loader = DataLoader(test, batch_size=bs, shuffle=False, num_workers=nw)

    meta = DatasetMeta(name=name, input_size=700, n_steps=n_steps, num_classes=num_classes)
    return train_loader, test_loader, meta
