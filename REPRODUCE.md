# Reproducing everything

Every command below is run from the repo root. Nothing here needs the cluster — it all
runs locally on Apple Silicon (MPS), CUDA, or CPU (auto-detected). Training the full audio
grid takes ~10–15 h on an M-series Mac; evaluation/analysis/plots take minutes.

> **Interpreter note.** Use a Python that has both `torch` and `tonic` installed (the audio
> loaders need `tonic`). In this project that's a pyenv 3.11.11 env; substitute your own.
> Every script adds the repo to `sys.path`, so no `pip install -e .` is required.

---

## 0. Environment

```bash
pip install -r requirements.txt      # torch, torchvision, numpy, scipy, pandas, matplotlib, pyyaml, tqdm
pip install tonic                    # SHD/SSC audio loaders
```

## 1. Data

Nothing to download by hand — it's fetched on first use into `data/` (gitignored):

- **sMNIST / psMNIST** — torchvision downloads MNIST automatically.
- **SHD** — `tonic` downloads Spiking Heidelberg Digits (small).
- **SSC** — `tonic` downloads Spiking Speech Commands (**~18 GB**; first epoch also builds a
  disk cache under `data/cache/`). Make sure you have the space.

## 2. Train

### 2a. Event audio (the multi-seed study) — SHD + SSC, seeds 0/1/2

The one-shot local driver trains all 8 models × {SHD, SSC} × seeds {0,1,2}, seed-outer so a
full first seed is available early. Checkpoints are per-epoch and resumable — kill and
restart any time.

```bash
./run_ssc_shd.sh
```

Equivalent explicit form (what the driver runs under the hood), per seed `S`:

```bash
MODELS="dmp_snn selective_dmp sel_conv dmp_conv dmp_conv_tri dmp_tri_sel mts_seldmp mts_conv"

python benchmarks/run_all.py --models $MODELS --datasets shd --seed S --batch-size 256 \
    --skip-existing --out benchmarks/results/metrics_local_shd_sS.csv
python benchmarks/run_all.py --models $MODELS --datasets ssc --seed S --batch-size 512 \
    --skip-existing --out benchmarks/results/metrics_local_ssc_sS.csv
```

Epochs default to each config's paper value (25). `--skip-existing` resumes an unfinished
cell and skips a finished one, so re-running is safe. Checkpoints land in
`benchmarks/checkpoints/{model}_{dataset}_s{seed}_ckpt.pt` (gitignored).

### 2b. Sequential MNIST (context; single seed)

```bash
MODELS="dmp_snn selective_dmp sel_conv dmp_conv dmp_conv_tri dmp_tri_sel mts_seldmp mts_conv"
python benchmarks/run_all.py --models $MODELS --datasets smnist psmnist --seed 42 --skip-existing
# or a single model:
python scripts/train.py --config configs/psmnist.yaml --model dmp_snn
```

## 3. Evaluate (no retraining — load checkpoints, score full test sets)

```bash
# audio — n=3 on both tasks → evaluation_audio.csv + convergence_audio.csv
python benchmarks/evaluate_all.py --datasets shd ssc --seeds 0 1 2 \
    --out benchmarks/results/evaluation_audio.csv \
    --conv-out benchmarks/results/convergence_audio.csv

# MNIST → evaluation_master.csv + convergence.csv
python benchmarks/evaluate_all.py --datasets smnist psmnist
```

`--seeds` filters by checkpoint filename *before* loading, so an in-progress checkpoint is
never opened (useful if you evaluate while training is still running — pass only the seeds
that are finished).

## 4. Analyze (multi-seed statistics)

```bash
python benchmarks/analyze_audio.py     # → audio_summary.csv, audio_paired.csv
```

Per model × dataset: mean ± std of final-epoch accuracy, Δ vs the `dmp_snn` baseline, and a
two-sided paired t-test (reported for any dataset with n ≥ 3 seeds).

## 5. Figures

```bash
python benchmarks/plot_audio.py        # SHD+SSC: accuracy bars, convergence, energy Pareto, params
python benchmarks/plot_eval.py         # MNIST: convergence, energy Pareto, accuracy-vs-epochs
python benchmarks/plot_results.py      # bar charts from metrics.csv
```

Figures write to `benchmarks/results/figures_audio/`, `figures_eval/`, `figures/`.

## 6. Report (self-contained HTML)

```bash
python benchmarks/build_report.py      # → benchmarking/audio_eval_report.html
```

Reads the audio CSVs + `figures_audio/` PNGs, embeds the figures as base64, and writes one
self-contained page (no external assets).

## 7. Refresh the committed showcase

After regenerating, copy the fresh outputs into `benchmarking/` (the committed record):

```bash
cp benchmarks/results/figures_audio/*.png benchmarking/audio/
cp benchmarks/results/{evaluation_audio,audio_summary,audio_paired}.csv benchmarking/audio/
cp benchmarks/results/figures_eval/{convergence_smnist,convergence_psmnist,energy_pareto,accuracy_epochs}.png benchmarking/mnist/
```

## 8. Test suite (run any time)

```bash
./test.sh            # unit tests, model build, reduce-to-DMP invariant, data loaders,
                     # checkpoint integrity, results coverage, --skip-existing guard
./test.sh --full     # + a training smoke test and plot generation
```

---

### Everything, in order

```bash
pip install -r requirements.txt && pip install tonic
./run_ssc_shd.sh                                     # train audio (long)
python benchmarks/run_all.py --datasets smnist psmnist --seed 42 --skip-existing   # train MNIST
python benchmarks/evaluate_all.py --datasets shd ssc --seeds 0 1 2 \
    --out benchmarks/results/evaluation_audio.csv --conv-out benchmarks/results/convergence_audio.csv
python benchmarks/evaluate_all.py --datasets smnist psmnist
python benchmarks/analyze_audio.py
python benchmarks/plot_audio.py && python benchmarks/plot_eval.py
python benchmarks/build_report.py
./test.sh
```
