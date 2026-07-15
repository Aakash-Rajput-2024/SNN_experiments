"""Tiny config system: YAML file merged over a dictionary of defaults."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULTS: Dict[str, Any] = {
    "seed": 42,
    "device": "auto",
    "dataset": {
        "name": "psmnist",          # psmnist | smnist | shd | ssc
        "data_root": "data",
        "batch_size": 128,
        "num_workers": 2,
        "n_steps": None,             # inferred per dataset if None
        "subset_train": None,        # cap #train samples (quick runs)
        "subset_test": None,
    },
    "model": {
        "name": "dmp_snn",           # fsnn | rsnn | dsnn | dmp_snn
        "hidden_sizes": [200, 200],
        "beta": 0.5,                 # paper: tau=2.0 → beta=0.5
        "threshold": 1.0,
        "alpha": 2.0,
        "reset": "subtract",
        "learn_beta": False,
        "readout_beta": 0.9,
        # dmp_snn:
        "mem_dim": 100,
        "mem_theta": 300.0,
        "mem_update_interval": 1,
        "tau": 2.0,
        "dropout": 0.0,
        "init_std": 0.02,
        # dsnn only:
        "max_delay": 16,
    },
    "train": {
        "epochs": 50,
        "lr": 5.0e-3,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "grad_clip": 0.0,            # paper: no grad clip for DMP-SNN
        "log_every": 20,
        "scheduler_step_size": 100,
        "scheduler_gamma": 0.5,
    },
    "output_dir": "outputs",
}


def merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path is None:
        return cfg
    with open(path, "r") as f:
        user = yaml.safe_load(f) or {}
    return merge_config(cfg, user)
