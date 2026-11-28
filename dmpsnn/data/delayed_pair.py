"""Delayed paired-associate task — ground-truth validator for the *horizon* axis.

``temporal_order`` validates the order axis, but cannot validate the horizon
axis: with only two markers, seeing the **second** one already reveals which came
first, so the label never requires spanning the gap (measured ``H*`` was 8
regardless of gap — correctly reporting that the task has no horizon demand).

This task removes that shortcut. Two symbols are drawn *independently*:

    slot 1 (step t1)        : A or B          → bit b1   (channels 0, 1)
    slot 2 (step t1 + gap)  : C or D          → bit b2   (channels 2, 3)
    GO cue (t2 + tail)      : channel 4
    channels 5..K-1         : label-independent distractors

    label = 2 * b1 + b2      (4-way: which *pair* was shown)

Why the label is the pair identity rather than XOR: the LMU memory is linear and
the decoder is linear, so the composition is linear in the input — and XOR is
provably not linearly separable. An XOR-labelled version of this task therefore
topped out near 0.6–0.7 accuracy, making per-sample ``H*`` noisy even though the
knee appeared at the right place. The four pair patterns are linearly separable,
so a linear decoder can reach 1.0 and ``H*`` is crisp.

Why it pins the horizon exactly:

* **Both symbols are required.** Slot 2 alone separates the 4 classes into 2
  pairs (0.5 accuracy); naming the pair needs slot 1 too. Reading at the GO cue,
  that requires a window reaching back to slot 1:
  **``H* = gap + tail + 1``**, identical for every sample.
* The expected curve therefore has two interpretable knees: chance (0.25) →
  0.5 once slot 2 is reachable → 1.0 once slot 1 is reachable.
* Placement is random, so absolute position carries no information.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from dmpsnn.data import DatasetMeta

#: Channel index of the GO cue — the probe reads the memory state here.
CUE_CHANNEL = 4
#: Minimum channels: A, B, C, D, cue.
MIN_CHANNELS = 5


def _make_split(
    n: int, K: int, T: int, gap: int, tail: int, distractor_rate: float,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(X, y, cue_pos)``. ``cue_pos`` is where the probe should read."""
    rows = torch.arange(n)

    span = gap + tail
    t1 = torch.randint(0, T - span, (n,), generator=gen)
    t2 = t1 + gap
    cue = t2 + tail

    b1 = torch.randint(0, 2, (n,), generator=gen)
    b2 = torch.randint(0, 2, (n,), generator=gen)

    X = torch.zeros(n, T, K)
    X[rows, t1, b1] = 1.0                 # channel 0 or 1
    X[rows, t2, 2 + b2] = 1.0             # channel 2 or 3
    X[rows, cue, CUE_CHANNEL] = 1.0
    y = (2 * b1 + b2).long()

    if K > MIN_CHANNELS and distractor_rate > 0:
        mask = torch.rand(n, T, generator=gen) < distractor_rate
        mask[rows, t1] = False            # never crowd a symbol or the cue
        mask[rows, t2] = False
        mask[rows, cue] = False
        sym = torch.randint(MIN_CHANNELS, K, (n, T), generator=gen)
        X.scatter_(2, sym.unsqueeze(-1), mask.unsqueeze(-1).float())

    return X, y, cue


def get_delayed_pair(dcfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DatasetMeta]:
    K = int(dcfg.get("num_symbols", 10))
    T = int(dcfg.get("seq_len", 128))
    gap = int(dcfg.get("gap", 32))
    tail = int(dcfg.get("tail", 4))
    distractor_rate = float(dcfg.get("distractor_rate", 0.02))
    assert K >= MIN_CHANNELS, f"need at least {MIN_CHANNELS} channels (A, B, C, D, cue)"
    assert gap >= 1 and gap + tail < T, f"gap+tail must be < seq_len ({T})"

    n_train = int(dcfg.get("n_train", 20000))
    n_test = int(dcfg.get("n_test", 4000))
    bs = int(dcfg.get("batch_size", 128))
    seed = int(dcfg.get("pair_seed", 1234))

    g_tr = torch.Generator().manual_seed(seed)
    g_te = torch.Generator().manual_seed(seed + 7919)
    Xtr, ytr, _ = _make_split(n_train, K, T, gap, tail, distractor_rate, g_tr)
    Xte, yte, _ = _make_split(n_test, K, T, gap, tail, distractor_rate, g_te)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True, drop_last=True)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=bs, shuffle=False)
    meta = DatasetMeta(name="delayed_pair", input_size=K, n_steps=T, num_classes=4)
    return train_loader, test_loader, meta
