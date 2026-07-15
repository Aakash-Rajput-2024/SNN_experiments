"""dmpsnn — a clean, reproducible implementation of the dual-memory-pathway SNN
and its baselines (vanilla feedforward, recurrent, delay-based), for benchmarking
the findings of Sun et al., "Algorithm-hardware co-design of neuromorphic networks
with dual memory pathways" (Nature Machine Intelligence, 2026).
"""

__version__ = "0.1.0"

from dmpsnn.models import build_model, MODEL_REGISTRY  # noqa: E402,F401

__all__ = ["build_model", "MODEL_REGISTRY", "__version__"]
