"""Multi-seed A/B on THIS machine — is Selective-DMP's regression real, and do
the new multi-timescale models help?

Trains a set of models on an S-MNIST (or PS-MNIST) *subset* for a few epochs
across several seeds, then reports mean±std best accuracy and s/epoch. This is
the local go/no-go before spending A100 hours: it separates a real accuracy gap
from seed noise (each model gets the same seeds), on equal params, same machine.

    python benchmarks/experiments/exp_seed_ab.py \
        --models dmp_snn selective_dmp mts_dmp dmp_ada \
        --seeds 0 1 2 --epochs 6 --subset-train 6000 --subset-test 2000

Everything is small on purpose — the point is *relative* ordering with variance,
not paper-scale accuracy.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics as stats
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from dmpsnn.data import get_dataset  # noqa: E402
from dmpsnn.engine import train_model  # noqa: E402
from dmpsnn.metrics import count_params  # noqa: E402
from dmpsnn.models import build_model  # noqa: E402
from dmpsnn.utils import get_device, set_seed  # noqa: E402

DEFAULT_MODELS = ["dmp_snn", "selective_dmp", "dmp_ada", "dmp_conv",
                  "dmp_tri", "dmp_tri_sel", "mts_dmp", "mts_seldmp"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--dataset", default="smnist", choices=["smnist", "psmnist"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--subset-train", type=int, default=6000)
    ap.add_argument("--subset-test", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--hidden", type=int, nargs="+", default=[200, 200])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="benchmarks/results/seed_ab.json")
    args = ap.parse_args()

    dev = get_device(args.device)
    print(f"device={dev}  dataset={args.dataset}  epochs={args.epochs}  "
          f"subset_train={args.subset_train}  seeds={args.seeds}")

    tcfg = dict(epochs=args.epochs, lr=args.lr, optimizer="adam", grad_clip=0.0,
                log_every=0, scheduler_step_size=0)

    # results[model] = {"acc": [...], "spe": [...]}
    results: dict[str, dict[str, list]] = {m: {"acc": [], "spe": [], "params": 0} for m in args.models}

    for seed in args.seeds:
        # rebuild loaders per seed so the subset draw itself varies with the seed
        dcfg = dict(name=args.dataset, data_root=args.data_root, batch_size=args.batch_size,
                    num_workers=args.num_workers, subset_train=args.subset_train,
                    subset_test=args.subset_test, subset_seed=seed)
        train_loader, test_loader, meta = get_dataset(dcfg)
        for name in args.models:
            set_seed(seed)
            model = build_model(name, input_size=meta.input_size, hidden_sizes=args.hidden,
                                num_classes=meta.num_classes, n_steps=meta.n_steps,
                                mem_dim=100, mem_theta=300.0)
            t0 = time.perf_counter()
            res = train_model(model, train_loader, test_loader, tcfg, dev, log=lambda *_: None)
            dt = time.perf_counter() - t0
            acc = res["best_acc"] * 100
            spe = res["train_time_per_epoch_s"]
            results[name]["acc"].append(acc)
            results[name]["spe"].append(spe)
            results[name]["params"] = count_params(model)["trainable"]
            print(f"  seed {seed} | {name:12s} | best_acc {acc:6.2f}% | {spe:6.1f}s/ep | {dt:5.0f}s total")

    # ---- report ----
    def ms(xs):
        return (stats.mean(xs), stats.pstdev(xs) if len(xs) > 1 else 0.0)

    print(f"\n=== {args.dataset} A/B — {len(args.seeds)} seeds, {args.epochs} epochs, "
          f"subset {args.subset_train}/{args.subset_test}, hidden {args.hidden} ===")
    print(f"{'model':14s} {'params':>8s} {'best_acc (mean±std)':>22s} {'s/epoch':>16s}")
    base = None
    rows = []
    for name in args.models:
        am, asd = ms(results[name]["acc"])
        sm, ssd = ms(results[name]["spe"])
        rows.append((name, results[name]["params"], am, asd, sm, ssd))
    for name, p, am, asd, sm, ssd in rows:
        delta = ""
        if name == "dmp_snn":
            base = am
        elif base is not None:
            delta = f"  (Δacc {am - base:+.2f} vs dmp)"
        print(f"{name:14s} {p:8d} {am:8.2f} ± {asd:4.2f} %   {sm:7.1f} ± {ssd:4.1f} s{delta}")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"\nsaved → {out}")


if __name__ == "__main__":
    main()
