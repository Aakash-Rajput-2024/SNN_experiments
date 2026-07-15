#!/usr/bin/env python
"""Reproduce the paper's 'context-dependent temporal demands' finding (Fig. 3a):
how DMP-SNN accuracy changes as the slow memory is updated less often
(mem_update_interval = skip length / dilation).

    python benchmarks/experiments/exp_skip_length.py --quick
    python benchmarks/experiments/exp_skip_length.py --dataset psmnist --epochs 8
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dmpsnn.data import get_dataset  # noqa: E402
from dmpsnn.engine import evaluate_accuracy, train_model  # noqa: E402
from dmpsnn.models import build_model  # noqa: E402
from dmpsnn.utils import DEFAULTS, get_device, merge_config, set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="psmnist")
    ap.add_argument("--intervals", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128])
    ap.add_argument("--data-root", default="../Code/data")
    ap.add_argument("--subset-train", type=int, default=None)
    ap.add_argument("--subset-test", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="benchmarks/results/figures/skip_length.png")
    args = ap.parse_args()

    cfg = merge_config(DEFAULTS, {
        "dataset": {"name": args.dataset, "data_root": args.data_root},
        "model": {"name": "dmp_snn", "hidden_sizes": args.hidden},
        "train": {"epochs": args.epochs},
    })
    if args.quick:
        cfg["dataset"]["subset_train"] = 2000
        cfg["dataset"]["subset_test"] = 1000
        cfg["train"]["epochs"] = 2
    if args.subset_train is not None:
        cfg["dataset"]["subset_train"] = args.subset_train
    if args.subset_test is not None:
        cfg["dataset"]["subset_test"] = args.subset_test

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    train_loader, test_loader, meta = get_dataset(cfg["dataset"])

    accs = []
    for iv in args.intervals:
        model = build_model(
            "dmp_snn",
            input_size=meta.input_size, num_classes=meta.num_classes, n_steps=meta.n_steps,
            hidden_sizes=cfg["model"]["hidden_sizes"], mem_dim=8, mem_theta=100.0,
            mem_update_interval=iv,
        )
        print(f"\n[skip={iv}] training on {meta.name} ...")
        train_model(model, train_loader, test_loader, cfg["train"], device)
        acc = evaluate_accuracy(model, test_loader, device)
        accs.append(acc)
        print(f"[skip={iv}] test acc = {acc * 100:.2f}%")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(args.intervals, [a * 100 for a in accs], "o-", color="#7F77DD")
    ax.set_xlabel("memory update interval (skip length)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"DMP-SNN on {meta.name}: temporal demand vs update rate")
    ax.set_xscale("log")
    fig.tight_layout()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"\nsaved {args.out}")
    print("intervals:", args.intervals)
    print("accuracy :", [round(a * 100, 2) for a in accs])


if __name__ == "__main__":
    main()
