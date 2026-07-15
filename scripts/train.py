#!/usr/bin/env python
"""Train and evaluate a single model on a single dataset.

Examples:
    python scripts/train.py --quick                       # fast smoke test
    python scripts/train.py --config configs/psmnist.yaml --model dmp_snn
    python scripts/train.py --model rsnn --dataset smnist --epochs 20
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from dmpsnn.data import get_dataset  # noqa: E402
from dmpsnn.engine import full_evaluate, train_model  # noqa: E402
from dmpsnn.metrics import count_params  # noqa: E402
from dmpsnn.models import build_model  # noqa: E402
from dmpsnn.utils import get_device, load_config, set_seed  # noqa: E402
from dmpsnn.utils.provenance import collect_provenance  # noqa: E402


def build(cfg, meta):
    mk = {**cfg["model"]}
    name = mk.pop("name")
    mk.update(input_size=meta.input_size, num_classes=meta.num_classes, n_steps=meta.n_steps)
    return name, build_model(name, **mk)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="fsnn|rsnn|dsnn|dmp_snn")
    ap.add_argument("--dataset", default=None, help="psmnist|smnist|shd|ssc")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--hidden", type=int, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=None, help="override cfg seed (for multi-seed runs)")
    ap.add_argument("--author", default=None, help="credit string (else $DMPSNN_AUTHOR)")
    ap.add_argument("--quick", action="store_true", help="tiny subset, 2 epochs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg["model"]["name"] = args.model
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.hidden:
        cfg["model"]["hidden_sizes"] = args.hidden
    if args.quick:
        cfg["dataset"]["subset_train"] = 2000
        cfg["dataset"]["subset_test"] = 1000
        cfg["train"]["epochs"] = min(cfg["train"]["epochs"], 2)
        cfg["model"]["hidden_sizes"] = [64]

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    print(f"device: {device}")

    train_loader, test_loader, meta = get_dataset(cfg["dataset"])
    name, model = build(cfg, meta)
    p = count_params(model)
    print(
        f"model={name} dataset={meta.name} "
        f"trainable={p['trainable']:,} frozen_buffers={p['frozen_buffers']:,}"
    )

    res = train_model(
        model, train_loader, test_loader, cfg["train"], device,
        checkpoint_dir=cfg["output_dir"], model_name=name, dataset_name=meta.name,
        seed=cfg["seed"],
    )
    ev = full_evaluate(model, test_loader, device)

    print("\n=== results ===")
    print(f"best acc         : {res['best_acc'] * 100:.2f}%")
    print(f"train time       : {res['train_time_s']:.1f}s "
          f"({res['train_time_per_epoch_s']:.1f}s/epoch)")
    print(f"inference latency: {ev['latency_ms_per_sample']:.3f} ms/sample "
          f"({ev['throughput_sps']:.0f} samples/s)")
    print(f"mean spikes/sample: {ev['mean_spikes']:.0f}   SynOps: {ev['syn_ops']:.3e}   "
          f"dense MACs: {ev['dense_macs']:.3e}")

    os.makedirs(cfg["output_dir"], exist_ok=True)
    prov = collect_provenance(args.author, cfg["seed"])
    out = dict(
        model=name,
        dataset=meta.name,
        params=p,
        train={k: res[k] for k in ("best_acc", "final_acc", "train_time_s",
                                   "train_time_per_epoch_s", "epochs")},
        history=res.get("history"),
        eval=ev,
        config=cfg,
        provenance=prov,
        timestamp=prov["timestamp"],
    )
    tag = f"{name}_{meta.name}_s{cfg['seed']}"
    jpath = os.path.join(cfg["output_dir"], f"{tag}.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    torch.save(model.state_dict(), os.path.join(cfg["output_dir"], f"{tag}.pt"))
    print(f"saved: {jpath}")


if __name__ == "__main__":
    main()
