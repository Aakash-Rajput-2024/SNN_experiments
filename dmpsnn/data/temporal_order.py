"""Temporal-order task — ground-truth validator for the temporal-demand probes.

The probes in ``dmpsnn/probes/`` claim to measure two things: how far back a
model must look (``H*``) and whether event *order* matters (``S``). A metric like
that is unfalsifiable unless it is first checked against a task whose answer is
known by construction. This is that task.

Channel layout (``num_symbols`` channels total, needs >= 3):

    0        marker A          — fires exactly once
    1        marker B          — fires exactly once
    2        GO cue            — fires once, ``tail`` steps after the second marker
    3..K-1   distractors       — random, label-independent

The two markers are ``gap`` steps apart at a **random** absolute position; the
label is simply which came first.

Three properties make it the right validator:

* **Required horizon is exact and identical for every sample.** Reading at the GO
  cue, relating the two markers needs a window reaching back to the first one:
  ``gap + tail + 1`` steps. The cue is what makes this a per-sample constant
  despite random placement.
* **Position leaks nothing.** Because placement is random, "which marker sits at
  absolute step p" carries no information — you must actually compare the two.
  (An earlier fixed-position version of this task was broken for exactly this
  reason: seeing the second marker alone determined the label.)
* **Class-conditional event counts are identical.** Both classes contain exactly
  one A, one B and one cue, and distractors are label-independent. So *no rate
  code can solve this task at all* → the order probe must collapse to chance.

Unlike ``assoc_recall`` (a Hebbian falsifier, where a linear temporal memory is
expected to score at chance and ``H*`` would therefore be meaningless), a linear
memory *can* solve this: the LMU state encodes the recent temporal profile, from
which order is linearly decodable.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from dmpsnn.data import DatasetMeta

#: Channel index of the GO cue — the probe reads the memory state here.
CUE_CHANNEL = 2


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
    a_first = torch.rand(n, generator=gen) < 0.5

    # A occupies the earlier slot when a_first, else the later one — so marker
    # *counts* are identical across classes and only the ordering differs.
    a_t = torch.where(a_first, t1, t2)
    b_t = torch.where(a_first, t2, t1)

    X = torch.zeros(n, T, K)
    X[rows, a_t, 0] = 1.0
    X[rows, b_t, 1] = 1.0
    X[rows, cue, CUE_CHANNEL] = 1.0
    y = (~a_first).long()

    if K > 3 and distractor_rate > 0:
        mask = torch.rand(n, T, generator=gen) < distractor_rate
        mask[rows, t1] = False          # never crowd a marker or the cue
        mask[rows, t2] = False
        mask[rows, cue] = False
        sym = torch.randint(3, K, (n, T), generator=gen)
        X.scatter_(2, sym.unsqueeze(-1), mask.unsqueeze(-1).float())

    return X, y, cue


def get_temporal_order(dcfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DatasetMeta]:
    K = int(dcfg.get("num_symbols", 8))
    T = int(dcfg.get("seq_len", 128))
    gap = int(dcfg.get("gap", 32))
    tail = int(dcfg.get("tail", 4))
    distractor_rate = float(dcfg.get("distractor_rate", 0.02))
    assert K >= 3, "need marker A, marker B and the GO cue"
    assert gap >= 1 and gap + tail < T, f"gap+tail must be < seq_len ({T})"

    n_train = int(dcfg.get("n_train", 20000))
    n_test = int(dcfg.get("n_test", 4000))
    bs = int(dcfg.get("batch_size", 128))
    seed = int(dcfg.get("order_seed", 1234))

    g_tr = torch.Generator().manual_seed(seed)
    g_te = torch.Generator().manual_seed(seed + 7919)
    Xtr, ytr, _ = _make_split(n_train, K, T, gap, tail, distractor_rate, g_tr)
    Xte, yte, _ = _make_split(n_test, K, T, gap, tail, distractor_rate, g_te)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True, drop_last=True)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=bs, shuffle=False)
    meta = DatasetMeta(name="temporal_order", input_size=K, n_steps=T, num_classes=2)
    return train_loader, test_loader, meta
