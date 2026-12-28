"""Progressive model-size ladder (S0-S4) with measured step profiling.

Each stage builds a real decoder, runs a forward/backward and one AdamW step on
deterministic synthetic packed data, and records measured phase times and peak
memory.  S4 is the formal width/context and is only run when explicitly
requested; a skipped stage is reported as SKIP, never as PASS.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import torch

from .config import CANDIDATE_45M, ModelConfig
from .model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from .optimizer import AdamW, AdamWConfig
from .profiling import peak_memory_bytes

_STAGE_SPECS = {
    "S0": (8, 8, 2, 4),
    "S1": (64, 64, 4, 8),
    "S2": (128, 128, 4, 16),
    "S3": (256, 256, 8, 16),
    "S4": (512, 512, 8, 32),
}


@dataclass(frozen=True)
class Stage:
    name: str
    width: int
    context: int
    heads: int
    relation: int
    slot_width: int
    blocks: int = 3
    slots: int = 3
    shortlist: int = 4
    pair_cap: int = 8
    rounds: int = 2
    vocab: int = 64

    def config(self) -> ModelConfig:
        config = ModelConfig(
            width=self.width,
            heads=self.heads,
            ffn=4 * self.width,
            blocks=self.blocks,
            vocab=self.vocab,
            context=self.context,
            selected=tuple(range(1, self.blocks + 1)),  # type: ignore[arg-type]
            relation=self.relation,
            slot_width=self.slot_width,
            slots=self.slots,
            shortlist=self.shortlist,
            pair_cap=self.pair_cap,
            rounds=self.rounds,
        )
        config.validate()
        return config


def stage(name: str) -> Stage:
    width, context, heads, relation = _STAGE_SPECS[name]
    return Stage(
        name=name,
        width=width,
        context=context,
        heads=heads,
        relation=relation,
        slot_width=max(4, min(64, width // 8)),
    )


def formal_config() -> ModelConfig:
    return CANDIDATE_45M


def profile_stage(
    stage_name: str,
    *,
    arm: str = "C0",
    device: torch.device | str = "cpu",
    precision: str = "fp32",
    rows: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Run one measured forward/backward/AdamW step for a stage."""

    spec = stage(stage_name)
    config = spec.config()
    backend = Backend(precision)
    model = ThreeArmDecoder(config, arm).to(backend.dtype).to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, config.vocab, (rows, config.context), generator=generator).to(device)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(device)
    optimizer = AdamW(
        list(model.named_parameters()),
        AdamWConfig(),
    )
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    def synchronize() -> None:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()

    synchronize()
    forward_start = time.perf_counter()
    logits, _ = model(tokens, segments, backend=backend)
    loss = causal_loss(logits, labels)
    synchronize()
    forward_seconds = time.perf_counter() - forward_start
    backward_start = time.perf_counter()
    loss.backward()
    synchronize()
    backward_seconds = time.perf_counter() - backward_start
    optimizer_start = time.perf_counter()
    optimizer.step(1e-4)
    synchronize()
    optimizer_seconds = time.perf_counter() - optimizer_start
    finite = bool(torch.isfinite(logits).all() and torch.isfinite(loss))
    gradient_norm = float(optimizer.last_grad_norm)
    metrics = {
        "stage": stage_name,
        "arm": arm,
        "config": config.to_json(),
        "parameter_count": model.parameter_count(),
        "rows": rows,
        "tokens": int(rows * config.context),
        "precision": precision,
        "device": str(device),
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "optimizer_seconds": optimizer_seconds,
        "step_seconds": forward_seconds + backward_seconds + optimizer_seconds,
        "loss": float(loss),
        "gradient_norm": gradient_norm,
        "finite": finite,
        "peak_memory_bytes": peak_memory_bytes(torch.device(device)),
        "status": "PASS" if finite and gradient_norm > 0 else "FAIL",
    }
    return metrics
