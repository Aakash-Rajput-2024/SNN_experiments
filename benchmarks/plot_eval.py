#!/usr/bin/env python
"""Evaluation figures for the publishability report.

Feeds on the outputs of ``evaluate_all.py``:
    benchmarks/results/evaluation_master.csv   (accuracy + energy per checkpoint)
    benchmarks/results/convergence.csv         (per-epoch val_acc)

Produces:
    convergence_<ds>.png   val_acc vs epoch (the cold-start / speed story)
    energy_pareto.png      accuracy vs SynOps (DMP dominates MNIST energy)
    accuracy_epochs.png    accuracy bars annotated with epochs-trained

    python benchmarks/plot_eval.py --outdir benchmarks/results/figures_eval
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from benchmarks.plot_results import COLORS, MODEL_ORDER  # noqa: E402

# models to draw on the convergence figure (the story), emphasised ones thicker
CONV_MODELS = ["dmp_snn", "selective_dmp", "sel_conv", "dmp_conv",
               "dmp_conv_tri", "dmp_tri_sel", "mts_seldmp"]
EMPHASIS = {"dmp_snn", "selective_dmp", "sel_conv"}


def convergence(conv_csv, out):
    df = pd.read_csv(conv_csv)
    for ds in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == ds]
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for m in CONV_MODELS:
            s = sub[sub["model"] == m].sort_values("epoch")
            if s.empty:
                continue
            emph = m in EMPHASIS
            ax.plot(s["epoch"], s["val_acc"] * 100, color=COLORS.get(m, "#888"),
                    lw=2.6 if emph else 1.3, ls="--" if m == "selective_dmp" else "-",
                    marker="o" if emph else None, ms=3, alpha=1.0 if emph else 0.7,
                    label=m, zorder=3 if emph else 2)
        ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy (%)")
        ax.set_title(f"convergence — {ds}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, ncol=2)
        fig.tight_layout(); fig.savefig(out / f"convergence_{ds}.png", dpi=140)
        plt.close(fig); print(f"  convergence_{ds}.png")


def _best(df):
    """One row per (model,dataset): most-trained checkpoint; drop chance-level baselines."""
    df = df.sort_values("epochs", ascending=False).drop_duplicates(["model", "dataset"])
    return df[df["accuracy"] > 0.30]


def energy_pareto(master_csv, out):
    df = _best(pd.read_csv(master_csv))
    datasets = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = df[df["dataset"] == ds]
        for _, r in sub.iterrows():
            ax.scatter(r["syn_ops"] / 1e6, r["accuracy"] * 100, s=90,
                       color=COLORS.get(r["model"], "#888"), edgecolor="white", lw=0.6, zorder=3)
            ax.annotate(r["model"], (r["syn_ops"] / 1e6, r["accuracy"] * 100),
                        fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("SynOps / sample  (×10⁶)"); ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"energy–accuracy — {ds}"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out / "energy_pareto.png", dpi=140)
    plt.close(fig); print("  energy_pareto.png")


def accuracy_epochs(master_csv, out):
    df = _best(pd.read_csv(master_csv))
    datasets = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = df[df["dataset"] == ds]
        present = [m for m in MODEL_ORDER if m in set(sub["model"])]
        sub = sub.set_index("model").reindex(present).reset_index()
        bars = ax.bar(sub["model"], sub["accuracy"] * 100,
                      color=[COLORS.get(m, "#888") for m in sub["model"]])
        for b, ep in zip(bars, sub["epochs"]):
            ax.annotate(f"e{int(ep)}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=6.5)
        lo = max(0, (sub["accuracy"].min() * 100) - 4)
        ax.set_ylim(lo, 100); ax.set_ylabel("test accuracy (%)"); ax.set_title(ds)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
    fig.suptitle("accuracy (bar label = epochs trained)")
    fig.tight_layout(); fig.savefig(out / "accuracy_epochs.png", dpi=140)
    plt.close(fig); print("  accuracy_epochs.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="benchmarks/results/evaluation_master.csv")
    ap.add_argument("--conv", default="benchmarks/results/convergence.csv")
    ap.add_argument("--outdir", default="benchmarks/results/figures_eval")
    args = ap.parse_args()
    out = pathlib.Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    print("writing eval figures:")
    if pathlib.Path(args.conv).is_file():
        convergence(args.conv, out)
    if pathlib.Path(args.master).is_file():
        energy_pareto(args.master, out)
        accuracy_epochs(args.master, out)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
