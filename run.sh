#!/usr/bin/env bash
# run.sh — Selective-DMP benchmark protocol.
#
#   ./run.sh quick            # ~20-40 min smoke: unit tests + all 5 models on
#                             #   S-MNIST + PS-MNIST (2000/1000 subset, 2 epochs).
#                             #   Proves everything runs and metrics/figures populate.
#   ./run.sh full             # paper-scale: S-MNIST then PS-MNIST, all 5 models,
#                             #   50 epochs each (~13-18 h on MPS). Overnight.
#   ./run.sh full --audio     # additionally SHD (requires: pip install tonic)
#   ./run.sh grad             # long-range credit-assignment figure (quick)
#
# The results CSV merges per (model,dataset) and train_model checkpoints every
# epoch into benchmarks/checkpoints/ and auto-resumes, so `full` is safe to
# interrupt and re-run. For an unattended run:
#   nohup ./run.sh full > run_full.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python}
MODE=${1:-quick}
shift || true

AUDIO=0
for a in "$@"; do
  [ "$a" = "--audio" ] && AUDIO=1
done

MODELS="fsnn rsnn dsnn dmp_snn selective_dmp lowrank_hebb_snn hebb_dmp_fast hebb_dmp_branch hebb_seldmp_fast hebb_seldmp_branch hebb_snn hebb_prior_snn dmp_ada dmp_conv dmp_tri dmp_tri_sel mts_dmp mts_seldmp dmp_conv_tri mts_conv sel_conv"

_check_tonic() {
  $PY -c "import tonic" 2>/dev/null || {
    echo "!! --audio needs the 'tonic' package: pip install tonic" >&2
    exit 1
  }
}

case "$MODE" in
  quick)
    # 0) unit sanity first — catches registration/shape/parity bugs before training.
    $PY tests/test_models.py
    # 1) all models on BOTH mnist variants (subset, 2 epochs, hidden [64]).
    $PY benchmarks/run_all.py --quick \
        --models $MODELS --datasets smnist psmnist \
        --out benchmarks/results/metrics_quick.csv
    if [ "$AUDIO" = 1 ]; then
      _check_tonic
      $PY benchmarks/run_all.py --quick \
          --models $MODELS --datasets shd \
          --out benchmarks/results/metrics_quick.csv
    fi
    $PY benchmarks/plot_results.py \
        --csv benchmarks/results/metrics_quick.csv \
        --outdir benchmarks/results/figures_quick
    echo ">> quick smoke done. See benchmarks/results/metrics_quick.csv and figures_quick/."
    ;;

  full)
    # Paper-scale. No --epochs/--hidden/--batch-size overrides → each dataset uses
    # its configs/<ds>.yaml paper settings (both 50 epochs; smnist lr=1e-3 batch=128,
    # psmnist lr=5e-3 batch=512). S-MNIST FIRST — it has never been run in this repo.
    #
    # If S-MNIST at batch=128 is too slow (~8-13 h), append `--batch-size 512` to the
    # smnist line below (a documented deviation from the paper config) to cut it to ~5 h.
    $PY benchmarks/run_all.py \
        --models $MODELS --datasets smnist \
        --out benchmarks/results/metrics.csv
    $PY benchmarks/run_all.py \
        --models $MODELS --datasets psmnist \
        --out benchmarks/results/metrics.csv
    if [ "$AUDIO" = 1 ]; then
      _check_tonic
      $PY benchmarks/run_all.py \
          --models $MODELS --datasets shd \
          --out benchmarks/results/metrics.csv
    fi
    $PY benchmarks/plot_results.py \
        --csv benchmarks/results/metrics.csv \
        --outdir benchmarks/results/figures
    # long-range credit assignment (fsnn vs dmp_snn vs selective_dmp)
    $PY benchmarks/experiments/exp_gradient_flow.py --warmup-epochs 1 \
        --out benchmarks/results/figures/gradient_flow.png
    echo ">> full benchmark done. See benchmarks/results/metrics.csv and figures/."
    ;;

  grad)
    $PY benchmarks/experiments/exp_gradient_flow.py --quick "$@"
    ;;

  *)
    echo "usage: ./run.sh {quick|full|grad} [--audio]" >&2
    exit 1
    ;;
esac
