"""Run provenance — capture everything needed to reproduce and credit a run.

Recorded: git commit + dirty flag, hostname, SLURM ids, GPU name, python/torch/
CUDA/numpy versions, a UTC timestamp, the seed, and an author/credit string.
Every probe is wrapped so a missing tool (no git, no CUDA) never breaks training.
"""
from __future__ import annotations

import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, Optional

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=_REPO, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def collect_provenance(author: Optional[str] = None,
                       seed: Optional[int] = None) -> Dict[str, Any]:
    prov: Dict[str, Any] = {}

    commit = _git("rev-parse", "HEAD")
    prov["git_commit"] = commit or "nogit"
    prov["git_branch"] = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    prov["git_dirty"] = (len(status.strip()) > 0) if status is not None else None

    try:
        import torch
        if torch.cuda.is_available():
            prov["gpu"] = torch.cuda.get_device_name(0)
            prov["gpu_count"] = torch.cuda.device_count()
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            prov["gpu"] = "mps"
            prov["gpu_count"] = 1
        else:
            prov["gpu"] = "cpu"
            prov["gpu_count"] = 0
        prov["torch"] = torch.__version__
        prov["cuda"] = getattr(torch.version, "cuda", None)
    except Exception:
        prov["gpu"] = "unknown"

    try:
        import numpy as np
        prov["numpy"] = np.__version__
    except Exception:
        pass

    prov["host"] = socket.gethostname()
    prov["python"] = platform.python_version()
    prov["platform"] = platform.platform()
    for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST"):
        v = os.environ.get(k)
        if v is not None:
            prov[k.lower()] = v
    prov["timestamp"] = datetime.now(timezone.utc).isoformat()
    prov["author"] = author or os.environ.get("DMPSNN_AUTHOR") or "unknown"
    if seed is not None:
        prov["seed"] = int(seed)
    return prov
