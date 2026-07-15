# Benchmarking

Committed results for every model on all three benchmarks. Checkpoints and datasets
are not in git (too large) — these figures + CSVs are the record.

## The headline

Multi-seed evaluation of the 8-model MTS-DMP family on event audio (**n = 3 seeds** on
both tasks, 25 epochs, final-epoch full-test accuracy):

- **SHD** — `mts_conv` (83.9%) and `mts_seldmp` (81.8%) lead the baseline (79.4%) on the
  mean, but **not significantly** (paired-t p = 0.29 / 0.24; seed variance overlaps).
- **SSC** — selectivity (`dmp_tri_sel` 57.1%, `selective_dmp` 55.3%) edges the baseline
  (52.9%) but not significantly; the **causal-conv branch significantly *hurts***
  (`dmp_conv`, `dmp_conv_tri` at p < 0.05).
- **The only statistically significant effect in the study is a negative one:** causal
  convolution degrades accuracy on the longer-context task.
- **MNIST** — saturated; every model clusters near ceiling. Context only (single seed).

Full narrative, figures, caveats, and publishability verdict:
**[`audio_eval_report.html`](audio_eval_report.html)** (open in a browser).

## Contents

| Folder | What's in it |
|--------|--------------|
| [`shd/`](shd/RESULTS.md) | SHD table (n = 3, Δ + paired-t vs baseline) |
| [`ssc/`](ssc/RESULTS.md) | SSC table (n = 3, Δ + paired-t vs baseline) |
| [`mnist/`](mnist/RESULTS.md) | sMNIST / psMNIST table + figures (single seed, context) |
| [`audio/`](audio/) | SHD+SSC figures (both panels per image) + raw CSVs |
| `audio_eval_report.html` | Standalone shareable report |

The four audio figures each show **SHD and SSC side by side**:
[accuracy bars](audio/accuracy_bars.png) ·
[convergence](audio/convergence.png) ·
[energy–accuracy Pareto](audio/energy_pareto.png) ·
[accuracy vs params](audio/params_accuracy.png).

## Regenerating everything

From the repo root (see [`../REPRODUCE.md`](../REPRODUCE.md) for the full pipeline):

```bash
# 1. evaluate all trained checkpoints on the full test sets → CSVs
python benchmarks/evaluate_all.py --datasets shd ssc --seeds 0 1 2 \
    --out benchmarks/results/evaluation_audio.csv \
    --conv-out benchmarks/results/convergence_audio.csv

# 2. multi-seed statistics (mean±std, Δ vs baseline, paired t-tests)
python benchmarks/analyze_audio.py

# 3. figures
python benchmarks/plot_audio.py          # audio (SHD+SSC)
python benchmarks/plot_eval.py           # MNIST convergence / Pareto / epochs
```

Then re-copy the refreshed figures/CSVs from `benchmarks/results/` into the dataset
folders here.
