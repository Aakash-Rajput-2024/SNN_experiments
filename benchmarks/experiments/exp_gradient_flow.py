#!/usr/bin/env python
"""Reproduce the long-range credit-assignment finding (Extended Data Fig. 4):
how far back in time a gradient survives.

We feed one PS-MNIST batch, backprop the final loss, and measure the norm of
the gradient reaching each input timestep. A vanilla FSNN's gradient vanishes
for early (distant) timesteps; the DMP-SNN's linear slow memory keeps it alive.

    python benchmarks/experiments/exp_gradient_flow.py --quick
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from dmpsnn.data import get_dataset  # noqa: E402
from dmpsnn.engine import train_model  # noqa: E402
from dmpsnn.models import build_model  # noqa: E402
from dmpsnn.utils import DEFAULTS, get_device, merge_config, set_seed  # noqa: E402

COLORS = {"fsnn": "#B4B2A9", "dmp_snn": "#7F77DD", "selective_dmp": "#3E9C55"}


def grad_per_timestep(model, x, y, device):
    """Return an array of gradient norms, one per input timestep."""
    model.eval()
    x = x.to(device).clone().requires_grad_(True)
    y = y.to(device)
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)
    model.zero_grad()
    loss.backward()
    # x.grad: (B, T, input_size) -> norm over batch & features per timestep
    g = x.grad.detach()
    return g.pow(2).sum(dim=(0, 2)).sqrt().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="psmnist")
    ap.add_argument("--hidden", type=int, nargs="+", default=[128])
    ap.add_argument("--warmup-epochs", type=int, default=1,
                    help="brief training so gradients are meaningful (0 = random init)")
    ap.add_argument("--data-root", default="../Code/data")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="benchmarks/results/figures/gradient_flow.png")
    args = ap.parse_args()

    cfg = merge_config(DEFAULTS, {
        "dataset": {"name": args.dataset, "data_root": args.data_root,
                    "subset_train": 2000, "subset_test": 1000},
        "model": {"hidden_sizes": args.hidden},
        "train": {"epochs": args.warmup_epochs},
    })
    if args.quick:
        cfg["model"]["hidden_sizes"] = [64]

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    train_loader, test_loader, meta = get_dataset(cfg["dataset"])
    xb, yb = next(iter(test_loader))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name in ("fsnn", "dmp_snn", "selective_dmp"):
        model = build_model(
            name, input_size=meta.input_size, num_classes=meta.num_classes,
            n_steps=meta.n_steps, hidden_sizes=cfg["model"]["hidden_sizes"],
        ).to(device)
        if args.warmup_epochs > 0:
            print(f"warmup-training {name} ...")
            train_model(model, train_loader, test_loader, cfg["train"], device,
                        log=lambda *_: None)
        g = grad_per_timestep(model, xb, yb, device)
        # smooth for readability
        k = 15
        ker = torch.ones(k) / k
        gs = torch.nn.functional.conv1d(
            torch.tensor(g).view(1, 1, -1), ker.view(1, 1, -1), padding=k // 2
        ).view(-1).numpy()
        ax.plot(gs, color=COLORS[name], label=name)
        print(f"{name}: grad norm @ t=0 (oldest) = {g[0]:.3e}, @ t=-1 (newest) = {g[-1]:.3e}")

    ax.set_xlabel("input timestep  (0 = oldest / most distant)")
    ax.set_ylabel("gradient norm reaching input")
    ax.set_yscale("log")
    ax.set_title(f"Long-range credit assignment on {meta.name}")
    ax.legend(frameon=False)
    fig.tight_layout()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
