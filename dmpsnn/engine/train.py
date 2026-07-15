from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from dmpsnn.engine.evaluate import evaluate_accuracy
from dmpsnn.utils.device import sync_device


def _ckpt_path(output_dir: str, model_name: str, dataset_name: str,
               seed: Optional[int] = None) -> str:
    os.makedirs(output_dir, exist_ok=True)
    tag = f"_s{seed}" if seed is not None else ""
    return os.path.join(output_dir, f"{model_name}_{dataset_name}{tag}_ckpt.pt")


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    tcfg: Dict[str, Any],
    device,
    log: Callable[[str], None] = print,
    checkpoint_dir: Optional[str] = None,
    model_name: str = "model",
    dataset_name: str = "dataset",
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    model.to(device)
    opt_name = tcfg.get("optimizer", "adam").lower()
    opt_cls = torch.optim.AdamW if opt_name == "adamw" else torch.optim.Adam
    opt = opt_cls(
        model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.0)
    )
    criterion = nn.CrossEntropyLoss()
    grad_clip = tcfg.get("grad_clip", 0.0)

    # LR scheduler (paper uses StepLR)
    scheduler = None
    sched_step = tcfg.get("scheduler_step_size", 0)
    if sched_step > 0:
        sched_gamma = tcfg.get("scheduler_gamma", 0.5)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=sched_step, gamma=sched_gamma)

    history = {"epoch": [], "train_loss": [], "val_acc": [], "epoch_time_s": []}
    best_acc = 0.0
    final_acc = 0.0
    total_train_time = 0.0
    start_epoch = 0
    total_epochs_trained = 0

    # ---- resume from checkpoint if available ----
    ckpt_file = None
    if checkpoint_dir:
        ckpt_file = _ckpt_path(checkpoint_dir, model_name, dataset_name, seed)
        if os.path.isfile(ckpt_file):
            try:
                ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state"])
                opt.load_state_dict(ckpt["opt_state"])
                if scheduler and "scheduler_state" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler_state"])
                start_epoch = ckpt["epoch"] + 1
                best_acc = ckpt.get("best_acc", 0.0)
                total_train_time = ckpt.get("total_train_time", 0.0)
                total_epochs_trained = ckpt.get("total_epochs_trained", start_epoch)
                history = ckpt.get("history", history)
                log(f"  ⟳ resumed from checkpoint: epoch {start_epoch}, "
                    f"best_acc {best_acc*100:.2f}%, "
                    f"total_epochs_trained {total_epochs_trained}")
            except Exception as e:
                log(f"  ! checkpoint at {ckpt_file} incompatible ({type(e).__name__}); "
                    f"starting fresh")
                start_epoch, best_acc, total_train_time, total_epochs_trained = 0, 0.0, 0.0, 0

    target_epochs = tcfg["epochs"]
    if start_epoch >= target_epochs:
        log(f"  already trained {start_epoch} epochs (target {target_epochs}), skipping")
        final_acc = best_acc
        return dict(
            history=history,
            best_acc=best_acc,
            final_acc=final_acc,
            train_time_s=total_train_time,
            train_time_per_epoch_s=total_train_time / max(1, total_epochs_trained),
            epochs=total_epochs_trained,
        )

    for ep in range(start_epoch, target_epochs):
        model.train()
        sync_device(device)
        t0 = time.perf_counter()
        running, nb = 0.0, 0
        pbar = tqdm(train_loader, desc=f"  epoch {ep}", leave=False,
                    disable=not sys.stdout.isatty())
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            running += loss.item()
            nb += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        sync_device(device)
        dt = time.perf_counter() - t0
        total_train_time += dt
        total_epochs_trained += 1

        final_acc = evaluate_accuracy(model, val_loader, device)
        best_acc = max(best_acc, final_acc)
        history["epoch"].append(ep)
        history["train_loss"].append(running / max(1, nb))
        history["val_acc"].append(final_acc)
        history["epoch_time_s"].append(dt)
        log(f"  epoch {ep}: loss {running / max(1, nb):.4f} | val_acc {final_acc * 100:.2f}% | {dt:.1f}s")
        if scheduler:
            scheduler.step()

        # ---- save checkpoint every epoch ----
        if ckpt_file:
            ckpt_dict = {
                    "epoch": ep,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "best_acc": best_acc,
                    "final_acc": final_acc,
                    "total_train_time": total_train_time,
                    "total_epochs_trained": total_epochs_trained,
                    "history": history,
                    "config": tcfg,
                }
            if scheduler:
                ckpt_dict["scheduler_state"] = scheduler.state_dict()
            torch.save(ckpt_dict, ckpt_file)

    return dict(
        history=history,
        best_acc=best_acc,
        final_acc=final_acc,
        train_time_s=total_train_time,
        train_time_per_epoch_s=total_train_time / max(1, total_epochs_trained),
        epochs=total_epochs_trained,
    )
