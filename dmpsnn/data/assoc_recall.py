"""Associative-recall / variable-binding benchmark — the Hebbian falsifier.

Each sequence (K one-hot symbols, ``input_size=K``):
  1. BINDING phase: P disjoint symbol pairs are shown, each pair's two symbols
     firing **at the same timestep** (the co-activation signal). Pairs are placed
     at random timesteps so "when" cannot encode "which pair".
  2. DELAY of D blank steps.
  3. QUERY: one pair's cue symbol is shown alone → the label is its PARTNER (K-way).

Pairs are **re-randomized every sequence**, so the correct partner is a *novel*
binding the network must store within the sequence. A scalar linear temporal
memory (DMP-SNN) or frozen recurrent weights (RSNN) cannot represent an arbitrary
re-randomized pairing → predicted ≈ chance (1/K); a Hebbian co-activation memory
(``fasthebb_snn`` / ``lowrank_hebb_snn`` and the grafts) can: ``C += s_a·s_bᵀ`` at
co-activation, cue ``s_a`` retrieves ``η·C·s_a ∝ s_b``.

Kill criterion: if DMP-SNN or RSNN also solve it, the "pairwise co-activation is a
distinct capability" premise is dead — stop before spending cluster time.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from dmpsnn.data import DatasetMeta


def _make_split(n: int, K: int, P: int, D: int, Lb: int, Lq: int,
                gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, int]:
    T = Lb + D + Lq
    X = torch.zeros(n, T, K)
    y = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        perm = torch.randperm(K, generator=gen)
        pairs = perm[: 2 * P].view(P, 2)                     # P disjoint pairs
        steps = torch.randperm(Lb, generator=gen)[:P]        # random binding times
        for p in range(P):
            a, b = int(pairs[p, 0]), int(pairs[p, 1])
            X[i, int(steps[p]), a] = 1.0
            X[i, int(steps[p]), b] = 1.0
        j = int(torch.randint(P, (1,), generator=gen))       # which pair is queried
        a, b = int(pairs[j, 0]), int(pairs[j, 1])
        if torch.rand(1, generator=gen).item() < 0.5:
            cue, tgt = a, b
        else:
            cue, tgt = b, a
        for q in range(Lq):
            X[i, Lb + D + q, cue] = 1.0
        y[i] = tgt
    return X, y, T


def get_assoc_recall(dcfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DatasetMeta]:
    K = int(dcfg.get("num_symbols", 16))
    P = int(dcfg.get("num_pairs", 4))
    D = int(dcfg.get("delay", 16))
    Lq = int(dcfg.get("query_steps", 4))
    Lb = int(dcfg.get("bind_window", P + 4))
    assert 2 * P <= K, "need 2*P <= num_symbols for disjoint pairs"
    assert P <= Lb, "bind_window must fit P pairs"

    n_train = int(dcfg.get("n_train", 20000))
    n_test = int(dcfg.get("n_test", 4000))
    bs = int(dcfg.get("batch_size", 128))
    seed = int(dcfg.get("assoc_seed", 1234))

    g_tr = torch.Generator().manual_seed(seed)
    g_te = torch.Generator().manual_seed(seed + 7919)
    Xtr, ytr, T = _make_split(n_train, K, P, D, Lb, Lq, g_tr)
    Xte, yte, _ = _make_split(n_test, K, P, D, Lb, Lq, g_te)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=bs, shuffle=True, drop_last=True)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=bs, shuffle=False)
    meta = DatasetMeta(name="assoc_recall", input_size=K, n_steps=T, num_classes=K)
    return train_loader, test_loader, meta
