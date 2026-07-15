from __future__ import annotations

from typing import Dict

import torch.nn as nn


def count_params(model: nn.Module) -> Dict[str, int]:
    """Parameter accounting. Frozen buffers (e.g. the LMU A_bar/B_bar) are the
    memory dynamics the DMP model does NOT learn, reported separately."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen_buffers = sum(b.numel() for b in model.buffers())
    return dict(trainable=trainable, total=total, frozen_buffers=frozen_buffers)
