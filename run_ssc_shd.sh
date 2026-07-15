#!/usr/bin/env bash
# run_ssc_shd.sh — overnight LOCAL training of SHD + SSC (event-based audio) with
# research-grade logging, monitoring, checkpointing and provenance.
#
#   ./run_ssc_shd.sh                       # SHD then SSC, key models, seeds 0 1 2
#   MODELS="dmp_snn sel_conv" ./run_ssc_shd.sh
#   DATASETS="shd" SEEDS="0" ./run_ssc_shd.sh
#   EPOCHS=25 BS_SHD=256 BS_SSC=512 ./run_ssc_shd.sh
#
# Everything is checkpointed per epoch and re-run-safe (--skip-existing resumes
# unfinished cells, skips finished ones). Kill and restart any time.
set -eo pipefail
cd "$(dirname "$0")"

# Pick an interpreter that actually has the deps (torch + tonic), regardless of
# which venv is active. The project env is pyenv 3.11.11 — NOT e.g. venvNLP, which
# has torch but no tonic and silently fails every cell at import.
pick_py() {
  for c in "$PYTHON" python python3 "$HOME/.pyenv/versions/3.11.11/bin/python"; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 || continue
    if "$c" -c "import torch, tonic" >/dev/null 2>&1; then echo "$c"; return 0; fi
  done
  return 1
}
PY=$(pick_py) || {
  echo "FATAL: no Python with both torch and tonic found." >&2
  echo "  You are probably in the wrong venv (saw: $(command -v python))." >&2
  echo "  Fix: run 'deactivate' first, or install tonic into this env:" >&2
  echo "       $(command -v python) -m pip install tonic" >&2
  exit 1
}
echo "using interpreter: $PY  ($($PY -V 2>&1))"

# -------- knobs --------
MODELS=${MODELS:-"dmp_snn selective_dmp sel_conv dmp_conv dmp_conv_tri dmp_tri_sel mts_seldmp mts_conv"}
DATASETS=${DATASETS:-"shd ssc"}
SEEDS=${SEEDS:-"0 1 2"}
BS_SHD=${BS_SHD:-256}          # SHD is tiny; 256 keeps enough gradient steps/epoch
BS_SSC=${BS_SSC:-512}          # SSC is large; 512 is ~1.6x faster and still ~147 steps/epoch
EPOCHS=${EPOCHS:-}             # empty => use each config's paper epoch count (25)
AUTHOR=${AUTHOR:-"Aakash Rajput <aakashrajput2004@gmail.com>"}

# -------- research-grade run directory --------
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RUN=runs_local/$STAMP
mkdir -p "$RUN"
LOG="$RUN/run.log"
MON="$RUN/monitor.log"

log(){ printf '%s | %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$LOG"; }

# environment / provenance snapshot (crediting + reproducibility)
GIT_COMMIT=$(git rev-parse --verify HEAD 2>/dev/null || echo nogit)
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then GIT_DIRTY=true; else GIT_DIRTY=false; fi
{
  echo "run_id       : $STAMP"
  echo "host         : $(hostname)"
  echo "uname        : $(uname -a)"
  echo "python       : $($PY -V 2>&1)"
  echo "device       : $($PY -c 'from dmpsnn.utils import get_device; print(get_device("auto"))' 2>/dev/null)"
  echo "torch        : $($PY -c 'import torch;print(torch.__version__)' 2>/dev/null)"
  echo "tonic        : $($PY -c 'import tonic;print(tonic.__version__)' 2>/dev/null)"
  echo "git_commit   : $GIT_COMMIT"
  echo "git_dirty    : $GIT_DIRTY"
  echo "models       : $MODELS"
  echo "datasets     : $DATASETS"
  echo "seeds        : $SEEDS"
  echo "bs_shd/bs_ssc: $BS_SHD / $BS_SSC   epochs: ${EPOCHS:-config}"
} > "$RUN/env.txt"
$PY -m pip freeze > "$RUN/pip_freeze.txt" 2>/dev/null || true
cp configs/shd.yaml configs/ssc.yaml "$RUN/" 2>/dev/null || true

# -------- background system monitor (every 30 s) --------
monitor() {
  echo "utc_time,rss_mb,cpu_pct,load1,mem_free_mb" > "$MON"
  while true; do
    local rss cpu load free
    rss=$(ps -o rss= -p $$ 2>/dev/null | awk '{print int($1/1024)}')
    cpu=$(ps -o %cpu= -p $$ 2>/dev/null | tr -d ' ')
    load=$(sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}')
    free=$(vm_stat 2>/dev/null | awk '/Pages free/{gsub(/\./,"",$3); print int($3*16384/1048576)}')
    printf '%s,%s,%s,%s,%s\n' "$(date -u +%H:%M:%S)" "${rss:-0}" "${cpu:-0}" "${load:-0}" "${free:-0}" >> "$MON"
    sleep 30
  done
}
monitor & MON_PID=$!
trap 'kill $MON_PID 2>/dev/null || true' EXIT

log "=== run $STAMP started ==="
log "logs -> $RUN | checkpoints -> benchmarks/checkpoints (per-epoch, resumable)"

# -------- train --------
# seed outer, dataset inner: every model finishes seed 0 (across all datasets)
# before seed 1 starts, so you have a full first-seed result to test/benchmark
# against as early as possible, instead of waiting on all 3 seeds of one dataset.
for SEED in $SEEDS; do
  for DS in $DATASETS; do
    [ "$DS" = "ssc" ] && BS=$BS_SSC || BS=$BS_SHD
    EP_ARG=""; [ -n "$EPOCHS" ] && EP_ARG="--epochs $EPOCHS"
    OUT="benchmarks/results/metrics_local_${DS}_s${SEED}.csv"
    CELL_LOG="$RUN/train_${DS}_s${SEED}.log"
    log ">> $DS seed=$SEED bs=$BS  (log: $(basename "$CELL_LOG"))"
    T0=$(date +%s)
    # -u: unbuffered stdout so epoch lines land in the log file live (for tail -f),
    # not batched up until the process exits. /usr/bin/time captures peak RSS + wall.
    { /usr/bin/time -l $PY -u benchmarks/run_all.py \
        --models $MODELS --datasets "$DS" --seed "$SEED" --batch-size "$BS" \
        --skip-existing --author "$AUTHOR" $EP_ARG --out "$OUT" ; } \
        > "$CELL_LOG" 2>&1 || log "!! $DS seed=$SEED exited non-zero (see $(basename "$CELL_LOG"))"
    log "   done $DS seed=$SEED in $(( $(date +%s) - T0 ))s"
  done
  printf '\033[1;32m✅ seed %s complete across all datasets — ready to test/benchmark ✅\033[0m\n' "$SEED" | tee -a "$LOG"
done

# -------- summary --------
log "=== consolidating results ==="
$PY - "$RUN" <<'PY' 2>&1 | tee -a "$LOG"
import glob, sys, pandas as pd
run = sys.argv[1]
fr = [pd.read_csv(f) for f in glob.glob("benchmarks/results/metrics_local_*.csv")]
if fr:
    df = pd.concat(fr, ignore_index=True)
    df = df.sort_values("best_acc", ascending=False).drop_duplicates(["model","dataset","seed"])
    piv = df.pivot_table(index="model", columns=["dataset","seed"], values="best_acc")*100
    piv.round(2).to_csv(f"{run}/summary.csv")
    print(piv.round(2).to_string())
    print(f"\nsummary -> {run}/summary.csv")
else:
    print("no local result CSVs found yet")
PY
log "=== run $STAMP finished ==="
printf '\033[1;32m\n✅ ALL TRAINING COMPLETE — %s ✅\n\033[0m\n' "$STAMP" | tee -a "$LOG"
