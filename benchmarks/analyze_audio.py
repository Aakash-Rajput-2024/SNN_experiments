#!/usr/bin/env python
"""Multi-seed statistical analysis of the SHD/SSC (audio) evaluation.

Feeds on ``evaluate_all.py --datasets shd ssc`` output:
    benchmarks/results/evaluation_audio.csv   (one row per model×dataset×seed)

For every (dataset, model) it aggregates across seeds — final-epoch full-test
accuracy (the reproducible headline number; == the saved weights' accuracy) and
best-over-training accuracy (an optimistic upper bound whose weights were NOT
saved) — reports mean ± population-std (the ``ms`` idiom from exp_seed_ab.py),
the paired Δ vs the ``dmp_snn`` baseline, and, when n≥3, a paired t-test p-value
(scipy.stats.ttest_rel). With n=2 (SSC) it reports mean±range and marks the
p-value "n/a (n=2)" — an honest 2-seed result is not a significance claim.

    python benchmarks/analyze_audio.py
    python benchmarks/analyze_audio.py --in benchmarks/results/evaluation_audio.csv

Outputs:
    benchmarks/results/audio_summary.csv   one row per (dataset, model) — Table 1
    benchmarks/results/audio_paired.csv    per-seed accuracy matrix (transparency)
"""
from __future__ import annotations

import argparse
import pathlib
import statistics as stats
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from scipy import stats as spstats  # noqa: E402

BASELINE = "dmp_snn"
# canonical display order (baseline first, then the grafts), audio subset
MODEL_ORDER = ["dmp_snn", "selective_dmp", "sel_conv", "dmp_conv", "dmp_conv_tri",
               "dmp_tri_sel", "mts_seldmp", "mts_conv"]


def ms(xs):
    """(mean, population-std) — pstdev so n=2 std == range/2 (matches exp_seed_ab)."""
    return (stats.mean(xs), stats.pstdev(xs) if len(xs) > 1 else 0.0)


def _order(models):
    known = [m for m in MODEL_ORDER if m in models]
    return known + sorted(m for m in models if m not in MODEL_ORDER)


def analyze(df: pd.DataFrame):
    summary_rows, paired_rows = [], []
    for ds in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == ds]
        # per-seed final-epoch accuracy, aligned by seed, for paired comparisons
        acc_by_model = {
            m: sub[sub["model"] == m].set_index("seed")["accuracy"].to_dict()
            for m in sub["model"].unique()
        }
        base_by_seed = acc_by_model.get(BASELINE, {})

        for m in _order(set(sub["model"])):
            g = sub[sub["model"] == m].sort_values("seed")
            seeds = list(g["seed"])
            n = len(seeds)
            fin = list(g["accuracy"])                 # final-epoch full-test acc
            best = list(g["best_acc"])                # optimistic peak
            fin_m, fin_s = ms(fin)
            best_m, best_s = ms(best)

            # paired Δ vs baseline on the common seeds (final-epoch acc)
            common = [s for s in seeds if s in base_by_seed and m != BASELINE]
            deltas = [acc_by_model[m][s] - base_by_seed[s] for s in common]
            delta_mean = stats.mean(deltas) if deltas else 0.0

            # paired t-test only with n>=3 paired samples
            if m == BASELINE:
                pval, pnote = None, "baseline"
            elif len(common) >= 3:
                _, pval = spstats.ttest_rel([acc_by_model[m][s] for s in common],
                                            [base_by_seed[s] for s in common])
                pnote = f"{pval:.4f}"
            else:
                pval, pnote = None, f"n/a (n={len(common)})"

            summary_rows.append(dict(
                dataset=ds, model=m, n_seeds=n,
                acc_final_mean=round(fin_m * 100, 2), acc_final_std=round(fin_s * 100, 2),
                acc_final_min=round(min(fin) * 100, 2), acc_final_max=round(max(fin) * 100, 2),
                acc_best_mean=round(best_m * 100, 2), acc_best_std=round(best_s * 100, 2),
                delta_final_vs_baseline=round(delta_mean * 100, 2),
                p_value_paired_t=pnote,
                params_trainable=int(g["params_trainable"].iloc[0]),
                params_frozen=int(g["params_frozen"].iloc[0]),
                mean_spikes=round(float(g["mean_spikes"].mean()), 1),
                syn_ops=round(float(g["syn_ops"].mean()), 1),
                dense_macs=round(float(g["dense_macs"].mean()), 1),
                latency_ms_per_sample=round(float(g["latency_ms_per_sample"].mean()), 3),
                throughput_sps=round(float(g["throughput_sps"].mean()), 1),
            ))
            for s in seeds:
                r = g[g["seed"] == s].iloc[0]
                paired_rows.append(dict(
                    dataset=ds, model=m, seed=int(s),
                    final_acc=round(r["accuracy"] * 100, 2),
                    best_acc=round(r["best_acc"] * 100, 2),
                    delta_final_vs_baseline=(round((r["accuracy"] - base_by_seed[s]) * 100, 2)
                                             if s in base_by_seed and m != BASELINE else 0.0),
                ))
    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows)


def _print_table(summary: pd.DataFrame):
    for ds in sorted(summary["dataset"].unique()):
        sub = summary[summary["dataset"] == ds].sort_values("acc_final_mean", ascending=False)
        n = int(sub["n_seeds"].max())
        print(f"\n=== {ds.upper()}  (n={n} seeds; final-epoch full-test accuracy) ===")
        print(f"{'model':14s} {'n':>2s} {'final acc mean±std':>20s} {'best acc':>10s} "
              f"{'Δ vs dmp':>9s} {'paired-t p':>12s}")
        for _, r in sub.iterrows():
            star = ""
            p = r["p_value_paired_t"]
            try:
                star = " *" if float(p) < 0.05 else ""
            except (TypeError, ValueError):
                star = ""
            print(f"{r['model']:14s} {int(r['n_seeds']):>2d} "
                  f"{r['acc_final_mean']:7.2f} ± {r['acc_final_std']:4.2f} %   "
                  f"{r['acc_best_mean']:7.2f}%  {r['delta_final_vs_baseline']:+7.2f}  "
                  f"{p:>12s}{star}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="benchmarks/results/evaluation_audio.csv")
    ap.add_argument("--out", default="benchmarks/results/audio_summary.csv")
    ap.add_argument("--paired-out", default="benchmarks/results/audio_paired.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    summary, paired = analyze(df)

    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    paired.to_csv(args.paired_out, index=False)
    _print_table(summary)
    print(f"\nwrote {args.out} ({len(summary)} rows) and {args.paired_out} ({len(paired)} rows)")
    print("note: paired t-test is two-sided, paired vs dmp_snn; reported for any dataset with n≥3 seeds.")


if __name__ == "__main__":
    main()
