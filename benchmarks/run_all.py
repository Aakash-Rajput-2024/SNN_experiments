#!/usr/bin/env python
"""Benchmark every model on every dataset and write one tidy results CSV.

Examples:
    python benchmarks/run_all.py --quick
    python benchmarks/run_all.py --datasets psmnist smnist --epochs 15 --hidden 128
    python benchmarks/run_all.py --models fsnn dmp_snn --datasets psmnist
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import warnings

# PyTorch's FFT ops on the MPS backend internally resize a scalar out-tensor,
# which emits a benign deprecation warning. It does not affect results.
warnings.filterwarnings(
    "ignore",
    message="An output with one or more elements was resized",
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dmpsnn.data import get_dataset  # noqa: E402
from dmpsnn.engine import full_evaluate, train_model  # noqa: E402
from dmpsnn.metrics import count_params  # noqa: E402
from dmpsnn.models import build_model  # noqa: E402
from dmpsnn.utils import DEFAULTS, get_device, load_config, merge_config, set_seed  # noqa: E402
from dmpsnn.utils.provenance import collect_provenance  # noqa: E402

# Default fallback sweep (fasthebb_snn excluded — assoc_recall-only; add explicitly).
ALL_MODELS = ["fsnn", "rsnn", "dsnn", "dmp_snn", "selective_dmp",
              "lowrank_hebb_snn", "hebb_dmp_fast", "hebb_dmp_branch",
              "hebb_seldmp_fast", "hebb_seldmp_branch", "hebb_snn", "hebb_prior_snn",
              "dmp_ada", "dmp_conv", "dmp_tri", "dmp_tri_sel", "mts_dmp", "mts_seldmp",
              "dmp_conv_tri", "mts_conv", "sel_conv"]
CONFIG_DIR = pathlib.Path(__file__).resolve().parents[1] / "configs"


def _ckpt_dir(cfg):
    return os.path.join(os.path.dirname(cfg.get("output_dir", "outputs")),
                        "benchmarks", "checkpoints")


def _cell_complete(cfg, model, dataset, seed):
    """True iff a checkpoint for (model,dataset,seed) already trained the full
    configured number of epochs — used by --skip-existing to never retrain a
    finished cell (only its own final-epoch checkpoint can satisfy this)."""
    path = os.path.join(_ckpt_dir(cfg), f"{model}_{dataset}_s{seed}_ckpt.pt")
    if not os.path.isfile(path):
        return False
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    done = int(ck.get("total_epochs_trained", int(ck.get("epoch", -1)) + 1))
    return done >= int(cfg["train"]["epochs"])


def run_one(model_name, meta, train_loader, test_loader, cfg, device, author=None):
    mk = {**cfg["model"], "name": model_name}
    name = mk.pop("name")
    mk.update(input_size=meta.input_size, num_classes=meta.num_classes, n_steps=meta.n_steps)
    model = build_model(name, **mk)
    p = count_params(model)
    print(f"\n>>> {name} on {meta.name} seed={cfg['seed']}  (trainable={p['trainable']:,})")
    ckpt_dir = _ckpt_dir(cfg)
    res = train_model(model, train_loader, test_loader, cfg["train"], device,
                      checkpoint_dir=ckpt_dir, model_name=name,
                      dataset_name=meta.name, seed=cfg["seed"])
    ev = full_evaluate(model, test_loader, device)
    prov = collect_provenance(author, cfg["seed"])
    return dict(
        model=name,
        dataset=meta.name,
        params_trainable=p["trainable"],
        params_frozen=p["frozen_buffers"],
        best_acc=res["best_acc"],
        final_acc=res["final_acc"],
        accuracy=ev["accuracy"],
        train_time_s=res["train_time_s"],
        train_time_per_epoch_s=res["train_time_per_epoch_s"],
        epochs=res["epochs"],
        latency_ms_per_sample=ev["latency_ms_per_sample"],
        throughput_sps=ev["throughput_sps"],
        mean_spikes=ev["mean_spikes"],
        syn_ops=ev["syn_ops"],
        dense_macs=ev["dense_macs"],
        hidden=str(cfg["model"]["hidden_sizes"]),
        seed=cfg["seed"],
        git_commit=prov.get("git_commit"),
        git_dirty=prov.get("git_dirty"),
        host=prov.get("host"),
        gpu=prov.get("gpu"),
        slurm_job=prov.get("slurm_job_id"),
        author=prov.get("author"),
        timestamp=prov.get("timestamp"),
    )


def _dataset_config(ds: str):
    """Load configs/<ds>.yaml (paper settings) merged over DEFAULTS. Falls back
    to DEFAULTS if no yaml exists."""
    path = CONFIG_DIR / f"{ds}.yaml"
    cfg = load_config(str(path)) if path.is_file() else merge_config(DEFAULTS, {})
    cfg["dataset"]["name"] = ds
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--datasets", nargs="+", default=["psmnist"])
    # Overrides default to None -> only applied if the user explicitly passes them,
    # so each dataset's paper settings (from configs/<ds>.yaml) are respected.
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--hidden", type=int, nargs="+", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--subset-train", type=int, default=None)
    ap.add_argument("--subset-test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="override cfg seed (per-seed sweep cell)")
    ap.add_argument("--author", default=None, help="credit string (else $DMPSNN_AUTHOR)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip any (model,dataset,seed) whose checkpoint already "
                         "trained the full configured epochs (never retrain finished cells)")
    ap.add_argument("--out", default="benchmarks/results/metrics.csv")
    args = ap.parse_args()

    device = get_device("auto")
    print(f"device: {device} | models={args.models} | datasets={args.datasets}")

    rows = []
    for ds in args.datasets:
        cfg = _dataset_config(ds)
        if args.seed is not None:
            cfg["seed"] = args.seed
        # explicit CLI overrides (only if provided)
        if args.epochs is not None:
            cfg["train"]["epochs"] = args.epochs
        if args.hidden is not None:
            cfg["model"]["hidden_sizes"] = args.hidden
        if args.batch_size is not None:
            cfg["dataset"]["batch_size"] = args.batch_size
        if args.data_root is not None:
            cfg["dataset"]["data_root"] = args.data_root
        if args.subset_train is not None:
            cfg["dataset"]["subset_train"] = args.subset_train
        if args.subset_test is not None:
            cfg["dataset"]["subset_test"] = args.subset_test
        if args.quick:
            cfg["dataset"]["subset_train"] = 2000
            cfg["dataset"]["subset_test"] = 1000
            cfg["train"]["epochs"] = 2
            cfg["model"]["hidden_sizes"] = [64]

        set_seed(cfg["seed"])
        print(f"\n=== {ds}: hidden={cfg['model']['hidden_sizes']} d={cfg['model']['mem_dim']} "
              f"theta={cfg['model']['mem_theta']} tau={cfg['model']['tau']} "
              f"lr={cfg['train']['lr']} epochs={cfg['train']['epochs']} "
              f"batch={cfg['dataset']['batch_size']} opt={cfg['train'].get('optimizer','adam')} ===")
        train_loader, test_loader, meta = get_dataset(cfg["dataset"])
        for m in args.models:
            if args.skip_existing and _cell_complete(cfg, m, meta.name, cfg["seed"]):
                print(f"  skip {m} on {meta.name} seed={cfg['seed']} — already trained "
                      f"{cfg['train']['epochs']} epochs (checkpoint complete)")
                continue
            try:
                rows.append(run_one(m, meta, train_loader, test_loader, cfg, device, args.author))
            except Exception as e:  # keep going if one config fails
                print(f"!! {m} on {ds} failed: {type(e).__name__}: {e}")

    df = pd.DataFrame(rows)
    if df.empty:
        # every requested cell was skipped (already complete) or failed — do NOT
        # write, so an existing results CSV is preserved rather than clobbered.
        print("no new rows (all requested cells already complete) — leaving "
              f"{args.out} untouched")
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # merge: keep previously-run (model,dataset,seed) rows, replace the ones just re-run
    if os.path.isfile(args.out) and not df.empty:
        old = pd.read_csv(args.out)
        if "seed" not in old.columns:
            old["seed"] = DEFAULTS["seed"]
        keys = set(zip(df["model"], df["dataset"], df["seed"]))
        old = old[~old.apply(lambda r: (r["model"], r["dataset"], r["seed"]) in keys, axis=1)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(args.out, index=False)
    # sidecar manifest: full provenance for this invocation (audit trail / crediting)
    manifest = os.path.splitext(args.out)[0] + ".manifest.json"
    with open(manifest, "w") as f:
        json.dump({"provenance": collect_provenance(args.author, args.seed),
                   "models": args.models, "datasets": args.datasets,
                   "seed": args.seed, "batch_size": args.batch_size}, f, indent=2)
    print(f"\nwrote {args.out} ({len(df)} rows total)")
    if not df.empty:
        cols = ["model", "dataset", "params_trainable", "accuracy",
                "latency_ms_per_sample", "mean_spikes", "syn_ops", "train_time_s"]
        with pd.option_context("display.float_format", lambda v: f"{v:,.3f}"):
            print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
