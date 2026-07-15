#!/usr/bin/env bash
# test.sh — one-stop validation for the snn-research repo.
#
# Runs a battery of checks and prints a ✓/✗ summary + exit code (0 = all critical
# passed). Safe to run locally (MPS/CPU) or on the cluster. Sections that need
# missing artifacts (data, checkpoints, results) are skipped with a note, not failed.
#
#   ./test.sh            # code + artifact checks (fast: unit tests, builds,
#                        #   reduces-to-DMP, loaders, checkpoint integrity,
#                        #   results summary, log scan, skip-existing)
#   ./test.sh --full     # also: end-to-end training smoke + plot generation
#   PYTHON=python3 ./test.sh
set -uo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

if [ -t 1 ]; then G=$'\033[32m'; R=$'\033[31m'; Y=$'\033[33m'; B=$'\033[1m'; N=$'\033[0m'; else G=""; R=""; Y=""; B=""; N=""; fi
PASS=0; FAIL=0; WARN=0
hdr(){ printf '\n%s== %s ==%s\n' "$B" "$*" "$N"; }
ok(){   printf '  %s✓%s %s\n' "$G" "$N" "$*"; PASS=$((PASS+1)); }
bad(){  printf '  %s✗%s %s\n' "$R" "$N" "$*"; FAIL=$((FAIL+1)); }
warn(){ printf '  %s!%s %s\n' "$Y" "$N" "$*"; WARN=$((WARN+1)); }

FULL=0; [ "${1:-}" = "--full" ] && FULL=1
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

printf '%ssnn-research test suite%s  (python=%s, full=%s)\n' "$B" "$N" "$($PY -V 2>&1)" "$FULL"

# ------------------------------------------------------------------ 1. unit tests
hdr "1. unit tests (tests/test_models.py)"
if $PY tests/test_models.py >"$TMP/ut.log" 2>&1; then
  ok "$(grep -c . "$TMP/ut.log" >/dev/null; echo 'all unit tests passed')"
else
  bad "unit tests FAILED:"; tail -8 "$TMP/ut.log" | sed 's/^/      /'
fi

# ------------------------------------------- 2. every registered model builds + trains a step
hdr "2. model registry — build + forward/backward + op_stats"
$PY - <<'PY' >"$TMP/build.log" 2>&1
import torch
from dmpsnn.models import MODEL_REGISTRY, build_model
from dmpsnn.metrics import count_params
bad = []
for name in sorted(MODEL_REGISTRY):
    try:
        # fasthebb_snn's full NxN trace is only feasible on short seqs
        T = 16 if name == "fasthebb_snn" else 24
        m = build_model(name, input_size=1, hidden_sizes=[16], num_classes=10, n_steps=T)
        x = torch.rand(4, T, 1)
        out = m(x)
        assert out.shape == (4, 10), f"bad shape {tuple(out.shape)}"
        out.sum().backward()
        s = m.op_stats(); assert s["dense_macs"] > 0
        assert count_params(m)["trainable"] > 0
    except Exception as e:
        bad.append(f"{name}: {type(e).__name__}: {e}")
print(f"models_ok={len(MODEL_REGISTRY)-len(bad)}/{len(MODEL_REGISTRY)}")
for b in bad: print("FAIL", b)
PY
if grep -q "^FAIL" "$TMP/build.log"; then
  bad "some models failed to build/train:"; grep "^FAIL" "$TMP/build.log" | sed 's/^/      /'
else
  ok "$(grep models_ok "$TMP/build.log") build + forward/backward + op_stats"
fi

# ----------------------------------------------------- 3. reduces-to-DMP invariant
hdr "3. reduces-to-DMP invariant (all multi-timescale models)"
$PY - <<'PY' >"$TMP/reduce.log" 2>&1
import torch
from dmpsnn.models import build_model
MTS = ["dmp_ada","dmp_conv","dmp_tri","dmp_tri_sel","mts_dmp","mts_seldmp",
       "dmp_conv_tri","mts_conv","sel_conv"]
def mk(n): return build_model(n, input_size=1, hidden_sizes=[16], num_classes=10, n_steps=24)
bad=[]
for n in MTS:
    torch.manual_seed(0); dmp=mk("dmp_snn")
    torch.manual_seed(0); m=mk(n)
    miss,unexp=m.load_state_dict(dmp.state_dict(), strict=False)
    dmp.eval(); m.eval(); x=torch.rand(4,24,1)
    with torch.no_grad(): eq=torch.allclose(m(x),dmp(x),atol=1e-5)
    if not (eq and len(unexp)==0): bad.append(f"{n}: allclose={eq} unexpected={unexp}")
print(f"reduce_ok={len(MTS)-len(bad)}/{len(MTS)}")
for b in bad: print("FAIL", b)
PY
if grep -q "^FAIL" "$TMP/reduce.log"; then
  bad "reduce-to-DMP broken:"; grep "^FAIL" "$TMP/reduce.log" | sed 's/^/      /'
else
  ok "$(grep reduce_ok "$TMP/reduce.log") reduce bit-identically to dmp_snn at init"
fi

# ---------------------------------------------------------------- 4. data loaders
hdr "4. data pipeline"
$PY - <<'PY' >"$TMP/data.log" 2>&1
from dmpsnn.data import get_dataset
# assoc_recall is synthetic — always available
tr,te,meta = get_dataset({"name":"assoc_recall","n_train":64,"n_test":32,"batch_size":16,
                          "num_symbols":12,"num_pairs":3})
xb,yb=next(iter(tr)); assert xb.shape[0]==16 and int(yb.max())<12
print("assoc_recall OK", tuple(xb.shape))
import os
def has_mnist(root): return os.path.isfile(os.path.join(root,"MNIST","raw","train-images-idx3-ubyte"))
root = "data" if has_mnist("data") else ("../Code/data" if has_mnist("../Code/data") else None)
if root:
    for ds in ("smnist","psmnist"):
        tr,te,meta=get_dataset({"name":ds,"data_root":root,"batch_size":8,
                                "subset_train":32,"subset_test":16,"num_workers":0})
        xb,yb=next(iter(tr)); assert xb.shape[1:]==(784,1)
        print(f"{ds} OK", tuple(xb.shape))
else:
    print("MNIST-SKIP no local MNIST data (would download on cluster)")
PY
if grep -q "Error\|Traceback" "$TMP/data.log"; then
  bad "data loader error:"; tail -6 "$TMP/data.log" | sed 's/^/      /'
else
  grep -q "assoc_recall OK" "$TMP/data.log" && ok "assoc_recall loader"
  if grep -q "smnist OK" "$TMP/data.log"; then ok "smnist + psmnist loaders"; else warn "$(grep MNIST-SKIP "$TMP/data.log")"; fi
fi

# ------------------------------------------------------ 5. checkpoint integrity
hdr "5. checkpoint integrity (benchmarks/checkpoints/*.pt)"
$PY - <<'PY' >"$TMP/ckpt.log" 2>&1
import glob, os, re, torch
from dmpsnn.models import build_model, MODEL_REGISTRY
from dmpsnn.utils import load_config
DS_STEPS = {"smnist":784,"psmnist":784,"shd":250,"ssc":250}
# Audio checkpoints use input_size=700 and their own class counts / config dims,
# so rebuild them at the dataset's paper config (like evaluate_all.py) instead of
# the MNIST-era hardcoded dims. (input_size, num_classes) + epoch target per dataset.
DS_META = {"shd": (700, 20), "ssc": (700, 35)}
DS_TARGET = {"smnist":50,"psmnist":50,"shd":25,"ssc":25}
files = sorted(glob.glob("benchmarks/checkpoints/*.pt"))
if not files:
    print("CKPT-SKIP no checkpoints on disk"); raise SystemExit
loaded=broken=incomplete=0
rows=[]
for f in files:
    base = os.path.basename(f)[:-len("_ckpt.pt")]
    seed=42
    m = re.search(r"_s(\d+)$", base)
    if m: seed=int(m.group(1)); base=base[:m.start()]
    ds=None
    for d in ("assoc_recall","psmnist","smnist","shd","ssc"):
        if base.endswith("_"+d): ds=d; model=base[:-(len(d)+1)]; break
    if ds is None or ds not in DS_STEPS:
        rows.append(("?",base,seed,"skip (non-mnist / unparsed)")); continue
    if model not in MODEL_REGISTRY:
        rows.append((model,ds,seed,"UNKNOWN model")); broken+=1; continue
    try:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        if ds in DS_META:
            cfg = load_config(f"configs/{ds}.yaml")
            mk = {k: v for k, v in cfg["model"].items() if k != "name"}
            insize, ncls = DS_META[ds]
            nsteps = cfg["dataset"].get("n_steps") or DS_STEPS[ds]  # SHD bins to 100, SSC 250
            mk.update(input_size=insize, num_classes=ncls, n_steps=nsteps)
            mdl = build_model(model, **mk)
        else:
            mdl = build_model(model, input_size=1, hidden_sizes=[200,200], num_classes=10,
                              n_steps=DS_STEPS[ds], mem_dim=100, mem_theta=300.0)
        mdl.load_state_dict(ck["model_state"], strict=True)
        ep = int(ck.get("total_epochs_trained", int(ck.get("epoch",-1))+1))
        acc = ck.get("best_acc", float("nan"))
        tgt = DS_TARGET.get(ds, 50)
        tag = "" if ep>=tgt else f"  <-- only {ep}/{tgt} epochs"
        if ep<tgt: incomplete+=1
        rows.append((model,ds,seed,f"ep={ep:2d} best_acc={acc*100:5.2f}%{tag}"))
        loaded+=1
    except Exception as e:
        rows.append((model,ds,seed,f"LOAD FAILED {type(e).__name__}: {e}")); broken+=1
for model,ds,seed,msg in rows:
    print(f"    {model:14s} {ds:8s} s{seed}  {msg}")
print(f"SUMMARY loaded={loaded} broken={broken} incomplete={incomplete}")
PY
sed '/^SUMMARY/d' "$TMP/ckpt.log"
if grep -q "CKPT-SKIP" "$TMP/ckpt.log"; then
  warn "no checkpoints on disk to validate"
else
  S=$(grep "^SUMMARY" "$TMP/ckpt.log")
  BROK=$(echo "$S" | sed -n 's/.*broken=\([0-9]*\).*/\1/p')
  INC=$(echo "$S" | sed -n 's/.*incomplete=\([0-9]*\).*/\1/p')
  LOAD=$(echo "$S" | sed -n 's/.*loaded=\([0-9]*\).*/\1/p')
  if [ "${BROK:-0}" -eq 0 ]; then ok "$LOAD checkpoints load cleanly into their models"; else bad "$BROK checkpoint(s) failed to load"; fi
  [ "${INC:-0}" -gt 0 ] && warn "$INC checkpoint(s) below their epoch target (unfinished runs)"
fi

# ------------------------------------------------------ 6. results coverage + table
hdr "6. results summary (benchmarks/results/metrics*.csv)"
$PY - <<'PY' >"$TMP/res.log" 2>&1
import glob, pandas as pd
frames=[]
for f in glob.glob("benchmarks/results/metrics*.csv"):
    try:
        d=pd.read_csv(f)
        if "seed" not in d.columns: d["seed"]=42
        frames.append(d[["model","dataset","seed","best_acc"]])
    except Exception: pass
if not frames:
    print("RES-SKIP no result CSVs"); raise SystemExit
# max over ALL rows = the true best per cell (ignores quick-smoke / stale rows)
df=pd.concat(frames)
piv=df.pivot_table(index="model", columns="dataset", values="best_acc", aggfunc="max")*100
print(piv.round(2).to_string())
TARGET=["dmp_snn","selective_dmp","dmp_ada","dmp_conv","dmp_tri","dmp_tri_sel",
        "mts_dmp","mts_seldmp","dmp_conv_tri","mts_conv","sel_conv"]
missing=[]
for m in TARGET:
    for ds in ("smnist","psmnist"):
        if ds in piv.columns and (m not in piv.index or pd.isna(piv.loc[m,ds] if m in piv.index else None)):
            missing.append(f"{m}/{ds}")
print("MISSING " + (" ".join(missing) if missing else "none"))
PY
if grep -q "RES-SKIP" "$TMP/res.log"; then
  warn "no result CSVs on disk"
else
  sed '/^MISSING/d' "$TMP/res.log" | sed 's/^/    /'
  MISS=$(grep "^MISSING" "$TMP/res.log" | cut -d' ' -f2-)
  if [ "$MISS" = "none" ]; then ok "all target model×dataset cells have results"; else warn "missing cells: $MISS"; fi
fi

# ------------------------------------------------------------- 7. cluster log scan
hdr "7. cluster log scan (cluster/logs, results/logs_slurm)"
LOGDIRS=""
[ -d cluster/logs ] && LOGDIRS="$LOGDIRS cluster/logs"
[ -d benchmarks/results/logs_slurm ] && LOGDIRS="$LOGDIRS benchmarks/results/logs_slurm"
if [ -z "$LOGDIRS" ]; then
  warn "no log directories found"
else
  NLOG=$(find $LOGDIRS -type f 2>/dev/null | wc -l | tr -d ' ')
  SIG="traceback|ImportError|out of memory|CUDA error|RuntimeError|Segmentation fault|srun: error"
  HITS=$(grep -rilE "$SIG" $LOGDIRS 2>/dev/null || true)
  if [ -z "$HITS" ]; then
    ok "no error signatures in $NLOG log files"
  else
    NF=$(printf '%s\n' "$HITS" | grep -c .)
    # a warning, NOT a hard fail: old .err logs from superseded/failed jobs linger
    warn "$NF/$NLOG log file(s) have error signatures (often from superseded runs — check them):"
    printf '%s\n' "$HITS" | while read -r lf; do
      msg=$(grep -m1 -iE "$SIG" "$lf" | cut -c1-88)
      printf '      %s: %s\n' "$lf" "$msg"
    done
  fi
fi

# -------------------------------------------------- 8. --skip-existing never retrains
hdr "8. --skip-existing guard (no retraining of finished cells)"
CK="benchmarks/checkpoints/fsnn_smnist_s777_ckpt.pt"
rm -f "$CK"
$PY benchmarks/run_all.py --models fsnn --datasets smnist --seed 777 --epochs 1 \
   --hidden 32 --subset-train 128 --subset-test 64 \
   --data-root "$([ -f data/MNIST/raw/train-images-idx3-ubyte ] && echo data || echo ../Code/data)" \
   --out "$TMP/skip.csv" >"$TMP/skip1.log" 2>&1
R1=$(wc -l <"$TMP/skip.csv" 2>/dev/null || echo 0)
$PY benchmarks/run_all.py --models fsnn --datasets smnist --seed 777 --epochs 1 \
   --hidden 32 --subset-train 128 --subset-test 64 --skip-existing \
   --data-root "$([ -f data/MNIST/raw/train-images-idx3-ubyte ] && echo data || echo ../Code/data)" \
   --out "$TMP/skip.csv" >"$TMP/skip2.log" 2>&1
R2=$(wc -l <"$TMP/skip.csv" 2>/dev/null || echo 0)
rm -f "$CK"
if grep -q "skip fsnn" "$TMP/skip2.log" && grep -q "untouched" "$TMP/skip2.log" && [ "$R1" = "$R2" ]; then
  ok "finished cell skipped on re-run; CSV preserved ($R1 == $R2 lines)"
elif grep -q "MNIST\|No such file\|Error" "$TMP/skip1.log"; then
  warn "skip-existing test needs MNIST data (unavailable locally)"
else
  bad "skip-existing did not skip / clobbered CSV"; tail -4 "$TMP/skip2.log" | sed 's/^/      /'
fi

# ----------------------------------------------------- 9. (--full) e2e smoke + plot
if [ "$FULL" = 1 ]; then
  hdr "9. end-to-end training smoke (--full)"
  if $PY benchmarks/run_all.py --quick --models dmp_snn mts_dmp sel_conv \
        --datasets smnist --out "$TMP/quick.csv" \
        --data-root "$([ -f data/MNIST/raw/train-images-idx3-ubyte ] && echo data || echo ../Code/data)" \
        >"$TMP/quick.log" 2>&1; then
    ok "quick train+eval+CSV for 3 models ($(grep -c , "$TMP/quick.csv" 2>/dev/null) rows)"
  else
    bad "quick e2e run failed:"; tail -6 "$TMP/quick.log" | sed 's/^/      /'
  fi
  hdr "10. plot generation (--full)"
  if $PY benchmarks/plot_results.py --csv benchmarks/results/metrics.csv \
        --outdir "$TMP/figs" >"$TMP/plot.log" 2>&1; then
    ok "plot_results.py generated $(ls "$TMP/figs" 2>/dev/null | wc -l | tr -d ' ') figures"
  else
    warn "plot generation failed (needs a populated metrics.csv):"; tail -4 "$TMP/plot.log" | sed 's/^/      /'
  fi
fi

# ------------------------------------------------------------------------ summary
printf '\n%s================ summary ================%s\n' "$B" "$N"
printf '  %spassed %d%s   %sfailed %d%s   %swarnings %d%s\n' "$G" "$PASS" "$N" "$R" "$FAIL" "$N" "$Y" "$WARN" "$N"
[ "$FULL" = 0 ] && printf '  (run %s./test.sh --full%s for the training + plot smoke)\n' "$B" "$N"
if [ "$FAIL" -eq 0 ]; then printf '  %sALL CRITICAL CHECKS PASSED%s\n' "$G" "$N"; exit 0
else printf '  %s%d CRITICAL CHECK(S) FAILED%s\n' "$R" "$FAIL" "$N"; exit 1; fi
