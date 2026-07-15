#!/usr/bin/env python
"""Turn benchmarks/results/metrics.csv into comparison figures.

    python benchmarks/plot_results.py
    python benchmarks/plot_results.py --csv benchmarks/results/metrics.csv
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

MODEL_ORDER = ["fsnn", "rsnn", "dsnn", "dmp_snn", "selective_dmp",
               "lowrank_hebb_snn", "fasthebb_snn", "hebb_snn", "hebb_prior_snn",
               "hebb_dmp_fast", "hebb_dmp_branch", "hebb_seldmp_fast", "hebb_seldmp_branch",
               "dmp_ada", "dmp_conv", "dmp_tri", "dmp_tri_sel", "mts_dmp", "mts_seldmp",
               "dmp_conv_tri", "mts_conv", "sel_conv"]
COLORS = {"fsnn": "#B4B2A9", "rsnn": "#E24B4A", "dsnn": "#BA7517", "dmp_snn": "#7F77DD",
          "selective_dmp": "#3E9C55", "lowrank_hebb_snn": "#2C7FB8", "fasthebb_snn": "#41B6C4",
          "hebb_snn": "#9E9AC8", "hebb_prior_snn": "#C7969C",
          "hebb_dmp_fast": "#DD8452", "hebb_dmp_branch": "#D1495B",
          "hebb_seldmp_fast": "#EDAE49", "hebb_seldmp_branch": "#8C6BAE",
          "dmp_ada": "#1B9E77", "dmp_conv": "#66A61E", "dmp_tri": "#E7298A",
          "dmp_tri_sel": "#A6761D", "mts_dmp": "#D95F02", "mts_seldmp": "#7570B3",
          "dmp_conv_tri": "#00857C", "mts_conv": "#B03060", "sel_conv": "#6A8D3F"}
MARKERS = ["o", "s", "^", "D", "v", "P"]


def _order(sub: pd.DataFrame) -> pd.DataFrame:
    present = [m for m in MODEL_ORDER if m in set(sub["model"])]
    return sub.set_index("model").reindex(present).reset_index()


def bar_metric(df, col, ylabel, out, fname, scale=1.0, logy=False):
    datasets = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = _order(df[df["dataset"] == ds])
        ax.bar(sub["model"], sub[col] * scale, color=[COLORS.get(m, "#888") for m in sub["model"]])
        ax.set_title(ds)
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle(ylabel)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=130)
    plt.close(fig)
    print(f"  {fname}")


def scatter(df, xcol, ycol, xlabel, ylabel, out, fname, logx=False, yscale=1.0):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    datasets = sorted(df["dataset"].unique())
    for di, ds in enumerate(datasets):
        for m in MODEL_ORDER:
            sub = df[(df["dataset"] == ds) & (df["model"] == m)]
            if sub.empty:
                continue
            ax.scatter(
                sub[xcol], sub[ycol] * yscale,
                color=COLORS.get(m, "#888"), marker=MARKERS[di % len(MARKERS)],
                s=90, edgecolor="white", linewidth=0.6,
                label=f"{m} / {ds}",
            )
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=130)
    plt.close(fig)
    print(f"  {fname}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmarks/results/metrics.csv")
    ap.add_argument("--outdir", default="benchmarks/results/figures")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    out = pathlib.Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    print("writing figures:")

    bar_metric(df, "accuracy", "test accuracy (%)", out, "accuracy.png", scale=100.0)
    bar_metric(df, "latency_ms_per_sample", "inference latency (ms/sample)", out, "inference_latency.png")
    bar_metric(df, "train_time_s", "training time (s)", out, "training_time.png")
    bar_metric(df, "mean_spikes", "mean spikes / sample", out, "spikes.png")
    bar_metric(df, "syn_ops", "estimated SynOps / sample", out, "energy_synops.png", logy=True)
    bar_metric(df, "params_trainable", "trainable parameters", out, "parameters.png")

    scatter(df, "params_trainable", "accuracy", "trainable parameters (log)",
            "test accuracy (%)", out, "accuracy_vs_params.png", logx=True, yscale=100.0)
    scatter(df, "syn_ops", "accuracy", "estimated SynOps / sample (log)",
            "test accuracy (%)", out, "accuracy_vs_energy.png", logx=True, yscale=100.0)

    print(f"done -> {out}")


if __name__ == "__main__":
    main()
