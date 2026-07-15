# Multi-Timescale DMP-SNN

A research codebase that takes the **DMP-SNN** spiking model from Sun et al. (*Nature
Machine Intelligence*, 2026) and asks a simple question: if the paper's model works
because it pairs a fast spiking path with a slow frozen memory, **what happens if we add
more timescales, input-selectivity, or neuron adaptation?**

The answer, told honestly across three benchmarks and multiple seeds, is in
[`benchmarking/`](benchmarking/). The short version: on event-based audio the extra
machinery mostly stays inside the seed noise, and the one clearly *significant* effect we
found is a **negative** one — adding a causal-convolution branch measurably hurts the
harder task. That's a real result, just not the one you'd hope to headline.

> **Status.** Reproduction of DMP-SNN + a family of 8 multi-timescale/selective variants,
> trained on sMNIST, psMNIST, SHD, and SSC. Audio results are multi-seed (n = 3).
> No new model shows a statistically significant accuracy *win* yet.

---

## What's here

- **A faithful DMP-SNN reproduction** — the paper's model and its FSNN/RSNN/DSNN baselines,
  pure PyTorch, from scratch.
- **The MTS-DMP family** — 8 models that are all the *same* DMP cell with different subsets
  of four identity-at-init branches (selective write, causal conv, medium-timescale memory,
  adaptive neuron). See [`architecture/`](architecture/) for the flowchart and the full
  breakdown of every model.
- **A rigorous evaluation** — multi-seed, full-test-set accuracy with paired t-tests, energy
  (SynOps) proxies, convergence curves, and an honest publishability verdict. See
  [`benchmarking/`](benchmarking/) and the standalone
  [report](benchmarking/audio_eval_report.html).

### The four branches, at a glance

| Branch | Idea | Derives from |
|--------|------|--------------|
| selective slow write | gate the memory write, keep the read frozen | Mamba/S6 selectivity on an LMU |
| causal conv (fast) | short depthwise conv on the fast path | TCN / WaveNet |
| medium branch | a 2nd, shorter-timescale Legendre memory | multi-timescale SSMs |
| adaptive neuron | LIF → ALIF (spike-frequency adaptation) | ALIF / LSNN |

None of these is individually novel — the contribution is the conservative recombination
into a spiking dual-memory model (all branches reduce to `dmp_snn` at init) and the
systematic ablation. [Full detail →](architecture/README.md)

---

## Repo layout

```
snn-research/
├── dmpsnn/               # the library
│   ├── core/             #   LIF/ALIF neurons, surrogate grad, Legendre & selective memory
│   ├── models/           #   dmp_snn, selective_dmp, mts_dmp (the family), fsnn/rsnn/dsnn …
│   ├── data/             #   sequential MNIST + SHD/SSC (via tonic)
│   ├── engine/           #   resumable per-epoch train loop + full_evaluate
│   ├── metrics/          #   params, spikes/SynOps, timing
│   └── utils/            #   device (MPS/CUDA/CPU), seed, config, provenance
├── configs/              # per-dataset YAML (smnist, psmnist, shd, ssc, assoc_recall)
├── benchmarks/           # code: run_all, evaluate_all, analyze_audio, plot_* , experiments/
│   └── results/          #   committed CSVs + figures (checkpoints are gitignored)
├── architecture/         # ← flowchart SVG + detailed model docs
├── benchmarking/         # ← committed results & figures for MNIST / SHD / SSC + report
├── scripts/train.py      # train ONE model on ONE dataset
├── tests/                # fast shape / reduce-to-DMP sanity checks
├── test.sh               # full local test suite (unit + build + checkpoints + coverage)
├── run_ssc_shd.sh        # local overnight driver for the audio benchmarks
├── run.sh                # local MNIST benchmark protocol (quick / full)
├── REPRODUCE.md          # every command to recreate the whole pipeline
└── junk/                 # parked cluster infra & scratch (gitignored)
```

Large things — the `data/` folder (~21 GB), trained `*.pt` checkpoints, and the parked
`junk/` — are **gitignored**. The committed record of results lives in `benchmarking/` and
`benchmarks/results/`.

---

## Install

```bash
cd snn-research
pip install -r requirements.txt      # torch, torchvision, numpy, scipy, pandas, matplotlib, pyyaml, tqdm
pip install tonic                    # only for the SHD/SSC audio benchmarks
```

No package install needed — every entry script adds the repo to `sys.path` (or
`pip install -e .` if you prefer `import dmpsnn` anywhere). Runs on Apple Silicon (MPS),
CUDA, or CPU, auto-detected.

## Quickstart

```bash
# sanity: unit tests + build/forward/backward + reduce-to-DMP invariant + checkpoint integrity
./test.sh

# smoke the whole pipeline on a tiny subset (~1–2 min on MPS)
python benchmarks/run_all.py --quick && python benchmarks/plot_results.py

# train one model on one dataset
python scripts/train.py --config configs/psmnist.yaml --model dmp_snn

# evaluate already-trained checkpoints → the results CSVs + figures + stats
python benchmarks/evaluate_all.py --datasets shd ssc --seeds 0 1 2 \
    --out benchmarks/results/evaluation_audio.csv --conv-out benchmarks/results/convergence_audio.csv
python benchmarks/analyze_audio.py
python benchmarks/plot_audio.py
```

Full end-to-end recreation (training included) is in **[`REPRODUCE.md`](REPRODUCE.md)**.

---

## Datasets & metrics

| Dataset | Source | Shape | Timescale `θ` |
|---------|--------|-------|:--:|
| `smnist` / `psmnist` | torchvision MNIST (± fixed permutation) | (784, 1) | 300 |
| `shd` | tonic — Spiking Heidelberg Digits | (100, 700) | 40 |
| `ssc` | tonic — Spiking Speech Commands | (250, 700) | 250 |

Per model × dataset we record: test **accuracy** (final-epoch and best), **params**
(trainable vs frozen memory), **latency / throughput** (wall-clock), **mean spikes**
(sparsity), and **SynOps** (an energy *proxy* — energy ∝ SynOps; the paper's custom-silicon
Joules can't be reproduced in software).

---

## The honest caveats

- **Final-epoch, not best.** Checkpoints save only the last epoch's weights, so the
  reproducible headline is final-epoch full-test accuracy. "Best" is an optimistic peak
  whose weights are gone.
- **No held-out validation set.** SHD/SSC ship train+test only, so any epoch-picking peeks
  at test — another reason final-epoch is the honest number.
- **n = 3.** Enough for a paired t-test, not enough to confirm small effects on noisy SSC.
- These are apples-to-apples reductions of one baseline at paper hyperparameters — an
  ablation study, not a tuned leaderboard.

## Citation

This work reproduces and extends:

> Sun, Su, Achterberg, Indiveri, Goodman & Akarca. *Algorithm–hardware co-design of
> neuromorphic networks with dual memory pathways.* Nature Machine Intelligence, 2026.
> doi:10.1038/s42256-026-01255-3
