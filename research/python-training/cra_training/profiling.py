"""Phase timing and memory measurement for complete training steps.

Only measured values are reported.  A CPU/MPS run never emits CUDA-only
counters, and static FLOPs estimates are never substituted for throughput.
"""

from __future__ import annotations

import resource
import time
from contextlib import ContextDecorator
from dataclasses import dataclass, field
from typing import Any


class PhaseTimer(ContextDecorator):
    """Wall-clock timer for one measured phase (data, forward, backward, step)."""

    def __init__(self):
        self.started = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> "PhaseTimer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, *_exc) -> bool:
        self.elapsed = time.perf_counter() - self.started
        return False


def peak_memory_bytes(device) -> int:
    """Measured peak memory for the active backend, or 0 when unavailable."""

    kind = getattr(device, "type", str(device))
    if kind == "cuda" and _cuda_available():
        import torch

        return int(torch.cuda.max_memory_allocated())
    if kind == "mps" and _mps_available():
        import torch

        return int(torch.mps.current_allocated_memory())
    # CPU: maximum resident set size is a process-wide upper bound, not a
    # tensor-only number; label it as such in reports.
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage)


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover - environment probe
        return False


def _mps_available() -> bool:
    try:
        import torch

        return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    except Exception:  # pragma: no cover - environment probe
        return False


@dataclass
class StepProfile:
    """Aggregated measurements for one training step."""

    forward_seconds: float = 0.0
    backward_seconds: float = 0.0
    optimizer_seconds: float = 0.0
    data_seconds: float = 0.0
    step_seconds: float = 0.0
    tokens: int = 0
    peak_memory_bytes: int = 0
    device: str = "cpu"

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.step_seconds if self.step_seconds > 0 else 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "forward_seconds": self.forward_seconds,
            "backward_seconds": self.backward_seconds,
            "optimizer_seconds": self.optimizer_seconds,
            "data_seconds": self.data_seconds,
            "step_seconds": self.step_seconds,
            "tokens": self.tokens,
            "tokens_per_second": self.tokens_per_second,
            "peak_memory_bytes": self.peak_memory_bytes,
            "device": self.device,
        }


def estimate_forward_flops(model, tokens: int) -> int:
    """Analytic, explicitly approximate forward FLOPs (2 x MAC).

    This is a traceable estimate for budgeting, not a hardware measurement.
    """

    config = model.config
    width = config.width
    ffn = config.ffn
    tokens = int(tokens)
    per_block = 4 * width * width + 6 * width * ffn
    dense = tokens * per_block
    # CRA replacement adds slot/relation work; count it as a documented
    # multiplier rather than pretending it is exact.
    cra_layers = 3 if model.arm == "C0" else 0
    cra_extra = tokens * 2 * width * (config.slots * (width + config.slot_width) + 6 * config.shortlist * config.relation)
    logits = tokens * 2 * width * config.vocab
    return int(2 * (dense + cra_layers * cra_extra + logits))
