"""Model registry. Import a model module to register it by name."""
from __future__ import annotations

from typing import Dict, Type

MODEL_REGISTRY: Dict[str, Type] = {}


def register(name: str):
    def deco(cls):
        cls.model_name = name
        MODEL_REGISTRY[name] = cls
        return cls

    return deco


# Populate the registry (order = display order).
from dmpsnn.models.fsnn import FSNN        # noqa: E402,F401
from dmpsnn.models.rsnn import RSNN        # noqa: E402,F401
from dmpsnn.models.dsnn import DSNN        # noqa: E402,F401
from dmpsnn.models.dmp_snn import DMPSNN   # noqa: E402,F401
from dmpsnn.models.selective_dmp import SelectiveDMPSNN   # noqa: E402,F401
from dmpsnn.models.hebbian_models import (   # noqa: E402,F401
    LowRankHebbSNN, FastHebbSNN, HebbSNN, HebbPriorSNN,
)
from dmpsnn.models.hebbian_grafts import (   # noqa: E402,F401
    HebbDMPFast, HebbDMPBranch, HebbSelectiveFast, HebbSelectiveBranch,
)
from dmpsnn.models.mts_dmp import (   # noqa: E402,F401
    DMPAdaptive, DMPConv, DMPTri, DMPTriSel, MTSDMP, MTSSelectiveDMP,
    DMPConvTri, MTSConv, SelConv,
)


def build_model(name: str, **kwargs):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model '{name}'; available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)


__all__ = ["MODEL_REGISTRY", "register", "build_model", "FSNN", "RSNN", "DSNN",
           "DMPSNN", "SelectiveDMPSNN"]
