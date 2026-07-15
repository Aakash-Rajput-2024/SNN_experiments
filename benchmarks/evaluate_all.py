#!/usr/bin/env python
"""Evaluate every trained checkpoint into one master table — no retraining.

Loads each ``benchmarks/checkpoints/*.pt``, rebuilds its model at the dataset's
paper config, restores the weights, and runs ``full_evaluate`` on the *full* test
set (accuracy + energy proxies: mean_spikes / syn_ops / dense_macs + latency),
tagging each row with the epochs actually trained. Also dumps every checkpoint's
per-epoch ``val_acc`` history for the convergence figures.

    python benchmarks/evaluate_all.py                 # eval all checkpoints
    python benchmarks/evaluate_all.py --models sel_conv dmp_snn --datasets smnist
    python benchmarks/evaluate_all.py --subset-test 2000   # faster, approx accuracy

Outputs:
    benchmarks/results/evaluation_master.csv   one row per checkpoint
    benchmarks/results/convergence.csv         (model,dataset,seed,epoch,val_acc)
"""
from __future__ import annotations

import argparse
import glob
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dmpsnn.data import get_dataset  # noqa: E402
from dmpsnn.engine import full_evaluate  # noqa: E402
from dmpsnn.metrics import count_params  # noqa: E402
from dmpsnn.models import MODEL_REGISTRY, build_model  # noqa: E402
from dmpsnn.utils import DEFAULTS, get_device, load_config, merge_config  # noqa: E402

CKPT_DIR = "benchmarks/checkpoints"
CONFIG_DIR = pathlib.Path(__file__).resolve().parents[1] / "configs"
KNOWN_DS = ("assoc_recall", "psmnist", "smnist", "shd", "ssc")


def _dataset_config(ds: str):
    path = CONFIG_DIR / f"{ds}.yaml"
    cfg = load_config(str(path)) if path.is_file() else merge_config(DEFAULTS, {})
    cfg["dataset"]["name"] = ds
    return cfg


def _parse(fname: str):
    """dmp_snn_smnist_s42_ckpt.pt -> ('dmp_snn','smnist',42);  handles no-seed legacy."""
    base = fname[:-len("_ckpt.pt")]
    seed = None
    m = re.search(r"_s(\d+)$", base)
    if m:
        seed = int(m.group(1)); base = base[:m.start()]
    for d in KNOWN_DS:
        if base.endswith("_" + d):
            return base[:-(len(d) + 1)], d, (seed if seed is not None else "legacy")
    return None, None, None


def _merge(path: str, new_df: pd.DataFrame, keys) -> pd.DataFrame:
    """Combine new_df with an existing CSV at `path`, replacing (not duplicating)
    any rows whose `keys` collide. Lets a second run (e.g. SSC after SHD) append
    into the same file instead of clobbering the first run's rows."""
    if new_df.empty:
        return new_df
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        try:
            old = pd.read_csv(path)
        except Exception:
            old = None
        if old is not None and not old.empty and set(keys).issubset(old.columns):
            k = lambda d: d[keys].astype(str).agg("|".join, axis=1)
            old = old[~k(old).isin(set(k(new_df)))]
            return pd.concat([old, new_df], ignore_index=True)
    return new_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="restrict to these models")
    ap.add_argument("--datasets", nargs="+", default=None, help="restrict to these datasets")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="restrict to these seeds (skips others by filename, before load — "
                         "e.g. avoids a live-training checkpoint). Legacy no-seed ckpts are skipped.")
    ap.add_argument("--subset-test", type=int, default=None, help="approx accuracy on a test subset (faster)")
    ap.add_argument("--data-root", default=None, help="override dataset data_root")
    ap.add_argument("--out", default="benchmarks/results/evaluation_master.csv")
    ap.add_argument("--conv-out", default="benchmarks/results/convergence.csv")
    args = ap.parse_args()

    device = get_device("auto")
    files = sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))
    print(f"device: {device} | {len(files)} checkpoints")

    loader_cache = {}          # (dataset) -> (test_loader, meta, cfg)
    rows, conv_rows = [], []
    for f in files:
        model, ds, seed = _parse(os.path.basename(f))
        if model is None or ds not in ("smnist", "psmnist", "shd", "ssc"):
            print(f"  skip {os.path.basename(f)} (unparsed / non-eval dataset)"); continue
        if args.models and model not in args.models:
            continue
        if args.datasets and ds not in args.datasets:
            continue
        # seed filter is applied BEFORE torch.load so an in-progress checkpoint
        # (currently being rewritten by a live training run) is never opened.
        if args.seeds is not None and (seed == "legacy" or seed not in args.seeds):
            continue
        if model not in MODEL_REGISTRY:
            print(f"  skip {model} (not in registry)"); continue
        try:
            ck = torch.load(f, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"  !! {os.path.basename(f)}: unreadable ({type(e).__name__})"); continue
        epochs = int(ck.get("total_epochs_trained", int(ck.get("epoch", -1)) + 1))

        # build test loader once per dataset
        if ds not in loader_cache:
            cfg = _dataset_config(ds)
            if args.data_root is not None:
                cfg["dataset"]["data_root"] = args.data_root
            if args.subset_test is not None:
                cfg["dataset"]["subset_test"] = args.subset_test
            try:
                _, test_loader, meta = get_dataset(cfg["dataset"])
            except Exception as e:
                print(f"  !! cannot load {ds} data: {type(e).__name__}: {e}"); loader_cache[ds] = None
            else:
                loader_cache[ds] = (test_loader, meta, cfg)
        if loader_cache[ds] is None:
            continue
        test_loader, meta, cfg = loader_cache[ds]

        # rebuild at the dataset's paper config + meta dims, restore weights
        mk = {**cfg["model"], "name": model}
        mk.pop("name")
        mk.update(input_size=meta.input_size, num_classes=meta.num_classes, n_steps=meta.n_steps)
        try:
            mdl = build_model(model, **mk)
            mdl.load_state_dict(ck["model_state"], strict=True)
            mdl.to(device)
        except Exception as e:
            print(f"  !! {model}/{ds}: rebuild/load failed: {type(e).__name__}: {e}"); continue
        ev = full_evaluate(mdl, test_loader, device)
        p = count_params(mdl)
        rows.append(dict(model=model, dataset=ds, seed=seed, epochs=epochs,
                         accuracy=ev["accuracy"], best_acc=ck.get("best_acc", ev["accuracy"]),
                         final_acc=ck.get("final_acc", ev["accuracy"]),
                         params_trainable=p["trainable"], params_frozen=p["frozen_buffers"],
                         mean_spikes=ev["mean_spikes"], syn_ops=ev["syn_ops"],
                         dense_macs=ev["dense_macs"],
                         latency_ms_per_sample=ev["latency_ms_per_sample"],
                         throughput_sps=ev["throughput_sps"]))
        for i, va in enumerate(ck.get("history", {}).get("val_acc", []), start=1):
            conv_rows.append(dict(model=model, dataset=ds, seed=seed, epoch=i, val_acc=va))
        print(f"  {model:14s} {ds:8s} s{seed}  ep={epochs:2d}  test_acc={ev['accuracy']*100:5.2f}%  "
              f"spikes={ev['mean_spikes']/1e3:5.1f}k synops={ev['syn_ops']/1e6:4.1f}M")

    if not rows:
        print("no checkpoints evaluated"); return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = _merge(args.out, pd.DataFrame(rows), ["model", "dataset", "seed"])
    df = df.sort_values(["dataset", "model", "seed"])
    df.to_csv(args.out, index=False)
    os.makedirs(os.path.dirname(args.conv_out), exist_ok=True)
    conv_df = _merge(args.conv_out, pd.DataFrame(conv_rows), ["model", "dataset", "seed"])
    if not conv_df.empty:
        conv_df = conv_df.sort_values(["dataset", "model", "seed", "epoch"])
    conv_df.to_csv(args.conv_out, index=False)
    print(f"\nwrote {args.out} ({len(df)} rows) and {args.conv_out} ({len(conv_df)} points)")

    for ds in df["dataset"].unique():
        sub = df[df["dataset"] == ds].copy()
        sub["acc%"] = (sub["accuracy"] * 100).round(2)
        sub["synops/1e6"] = (sub["syn_ops"] / 1e6).round(1)
        print(f"\n=== {ds} ===")
        print(sub[["model", "acc%", "epochs", "params_trainable", "synops/1e6"]].to_string(index=False))


if __name__ == "__main__":
    main()
