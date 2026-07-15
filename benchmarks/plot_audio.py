#!/usr/bin/env python
"""Publication figures for the SHD/SSC (audio) multi-seed evaluation.

Feeds on:
    benchmarks/results/audio_summary.csv     (analyze_audio.py — per model×dataset)
    benchmarks/results/convergence_audio.csv (evaluate_all.py   — per-epoch val_acc)

Produces (benchmarks/results/figures_audio/):
    accuracy_bars.png     final-epoch acc, mean±std across seeds, baseline outlined
    convergence.png       seed-averaged val_acc vs epoch, ±std band on key models
    energy_pareto.png     accuracy vs SynOps, Pareto frontier drawn
    params_accuracy.png   accuracy vs trainable params

    python benchmarks/plot_audio.py
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmarks.plot_results import COLORS  # noqa: E402

BASELINE = "dmp_snn"
AUDIO_ORDER = ["dmp_snn", "selective_dmp", "sel_conv", "dmp_conv", "dmp_conv_tri",
               "dmp_tri_sel", "mts_seldmp", "mts_conv"]
# the models to spotlight on the (busy) convergence plot, per the story
EMPHASIS = {"dmp_snn", "mts_conv", "mts_seldmp"}


def _order(models):
    present = [m for m in AUDIO_ORDER if m in set(models)]
    return present + sorted(m for m in set(models) if m not in AUDIO_ORDER)


def _c(m):
    return COLORS.get(m, "#888")


def accuracy_bars(summary, out):
    datasets = sorted(summary["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = summary[summary["dataset"] == ds]
        models = _order(sub["model"])
        sub = sub.set_index("model").reindex(models).reset_index()
        n = int(sub["n_seeds"].max())
        x = np.arange(len(models))
        bars = ax.bar(x, sub["acc_final_mean"], yerr=sub["acc_final_std"], capsize=3,
                      color=[_c(m) for m in models],
                      edgecolor=["black" if m == BASELINE else "white" for m in models],
                      linewidth=[2.0 if m == BASELINE else 0.6 for m in models],
                      error_kw=dict(lw=1.0, alpha=0.7))
        for b, m, mean in zip(bars, models, sub["acc_final_mean"]):
            ax.annotate(f"{mean:.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=7,
                        fontweight="bold" if m in EMPHASIS else "normal")
        base_mean = sub.loc[sub["model"] == BASELINE, "acc_final_mean"]
        if not base_mean.empty:
            ax.axhline(base_mean.iloc[0], color=_c(BASELINE), ls=":", lw=1.2, alpha=0.8, zorder=0)
        lo = max(0, sub["acc_final_mean"].min() - sub["acc_final_std"].max() - 4)
        ax.set_ylim(lo, min(100, sub["acc_final_mean"].max() + sub["acc_final_std"].max() + 6))
        ax.set_xticks(x); ax.set_xticklabels(models, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("final-epoch test accuracy (%)")
        ax.set_title(f"{ds.upper()}  (n={n}; error bars = ±1 std)")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Accuracy across seeds — baseline dmp_snn outlined (black)")
    fig.tight_layout(); fig.savefig(out / "accuracy_bars.png", dpi=140)
    plt.close(fig); print("  accuracy_bars.png")


def convergence(conv_csv, out):
    df = pd.read_csv(conv_csv)
    # seed-average per (dataset, model, epoch)
    agg = (df.groupby(["dataset", "model", "epoch"])["val_acc"]
             .agg(["mean", "std", "count"]).reset_index())
    datasets = sorted(agg["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.7), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = agg[agg["dataset"] == ds]
        for m in _order(sub["model"]):
            s = sub[sub["model"] == m].sort_values("epoch")
            if s.empty:
                continue
            emph = m in EMPHASIS
            mean = s["mean"].to_numpy() * 100
            ax.plot(s["epoch"], mean, color=_c(m),
                    lw=2.6 if emph else 1.2, ls=":" if m == BASELINE else "-",
                    marker="o" if emph else None, ms=3, alpha=1.0 if emph else 0.65,
                    label=m, zorder=3 if emph else 2)
            if emph:
                sd = s["std"].fillna(0).to_numpy() * 100
                ax.fill_between(s["epoch"], mean - sd, mean + sd, color=_c(m), alpha=0.13, zorder=1)
        ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"convergence — {ds.upper()} (seed-averaged, ±std on key models)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(out / "convergence.png", dpi=140)
    plt.close(fig); print("  convergence.png")


def _pareto_front(pts):
    """pts: list of (x=synops, y=acc, model). Maximise acc, minimise synops."""
    order = sorted(pts, key=lambda p: (p[0], -p[1]))
    front, best_y = [], -1
    for x, y, m in order:
        if y > best_y:
            front.append((x, y, m)); best_y = y
    return front


def energy_pareto(summary, out):
    datasets = sorted(summary["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = summary[summary["dataset"] == ds]
        pts = [(r["syn_ops"] / 1e6, r["acc_final_mean"], r["model"]) for _, r in sub.iterrows()]
        for x, y, m in pts:
            ax.scatter(x, y, s=110 if m in EMPHASIS else 80, color=_c(m),
                       edgecolor="black" if m == BASELINE else "white",
                       lw=1.6 if m == BASELINE else 0.6, zorder=3)
            ax.annotate(m, (x, y), fontsize=6.8, xytext=(4, 3), textcoords="offset points")
        front = _pareto_front(pts)
        if len(front) >= 2:
            fx = [p[0] for p in front]; fy = [p[1] for p in front]
            ax.plot(fx, fy, color="#444", ls="--", lw=1.2, alpha=0.7, zorder=2,
                    label="Pareto frontier")
            ax.legend(fontsize=8, frameon=False, loc="lower right")
        ax.set_xlabel("SynOps / sample  (×10⁶, energy proxy →)")
        ax.set_ylabel("final-epoch test accuracy (%)")
        ax.set_title(f"energy–accuracy — {ds.upper()}"); ax.grid(alpha=0.25)
    fig.suptitle("Energy–accuracy trade-off (up-left is better)")
    fig.tight_layout(); fig.savefig(out / "energy_pareto.png", dpi=140)
    plt.close(fig); print("  energy_pareto.png")


def params_accuracy(summary, out):
    datasets = sorted(summary["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = summary[summary["dataset"] == ds]
        for _, r in sub.iterrows():
            m = r["model"]
            ax.errorbar(r["params_trainable"] / 1e3, r["acc_final_mean"], yerr=r["acc_final_std"],
                        fmt="o", ms=9 if m in EMPHASIS else 7, color=_c(m),
                        mec="black" if m == BASELINE else "white",
                        mew=1.6 if m == BASELINE else 0.6, capsize=2, elinewidth=0.8, alpha=0.9,
                        zorder=3)
            ax.annotate(m, (r["params_trainable"] / 1e3, r["acc_final_mean"]),
                        fontsize=6.8, xytext=(4, 3), textcoords="offset points")
        base = sub[sub["model"] == BASELINE]
        if not base.empty:
            ax.axhline(base["acc_final_mean"].iloc[0], color=_c(BASELINE), ls=":", lw=1.1, alpha=0.7)
        ax.set_xlabel("trainable parameters (×10³)")
        ax.set_ylabel("final-epoch test accuracy (%)")
        ax.set_title(f"accuracy vs params — {ds.upper()}"); ax.grid(alpha=0.25)
    fig.suptitle("Parameter budget vs accuracy (dotted line = dmp_snn baseline)")
    fig.tight_layout(); fig.savefig(out / "params_accuracy.png", dpi=140)
    plt.close(fig); print("  params_accuracy.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="benchmarks/results/audio_summary.csv")
    ap.add_argument("--conv", default="benchmarks/results/convergence_audio.csv")
    ap.add_argument("--outdir", default="benchmarks/results/figures_audio")
    args = ap.parse_args()

    out = pathlib.Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(args.summary)
    print("writing audio figures:")
    accuracy_bars(summary, out)
    if pathlib.Path(args.conv).is_file():
        convergence(args.conv, out)
    energy_pareto(summary, out)
    params_accuracy(summary, out)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
