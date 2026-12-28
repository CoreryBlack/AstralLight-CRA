"""Minimal but complete research training runtime and release gating.

Formal pretraining is fail-closed: ``TrainingAuthorization`` refuses a formal
profile unless Gate 0-PY passed, the corpus is admitted and the tokenizer is
frozen.  Synthetic fixtures (tiny learning tests) run under an explicitly
non-formal profile and their results can never be read as formal evidence.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from .checkpoint import CheckpointIdentity, load_checkpoint, save_checkpoint
from .config import ModelConfig
from .data import (
    DataError,
    PackedStream,
    Packing,
    batch_tensors,
    supervised_token_count,
    supervised_token_count_packed,
)
from .model import (
    Backend,
    ThreeArmDecoder,
    causal_loss,
    causal_targets,
    causal_targets_packed,
)
from .optimizer import AdamW, CosineSchedule
from .precision import POLICIES, get_policy
from .profiling import PhaseTimer, peak_memory_bytes


class TrainingError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainingAuthorization:
    """Explicit release state; formal training is fail-closed."""

    profile: str  # "synthetic" or "formal"
    gate0_status: str = "NOT_RUN"  # PASS / FAIL / PARTIAL / BLOCKED / NOT_RUN
    corpus_admitted: bool = False
    tokenizer_frozen: bool = False

    def validate(self) -> None:
        if self.profile not in {"synthetic", "formal"}:
            raise TrainingError("profile must be synthetic or formal")
        if self.gate0_status not in {"PASS", "FAIL", "PARTIAL", "BLOCKED", "NOT_RUN"}:
            raise TrainingError("invalid Gate 0-PY status")
        if self.profile == "formal":
            if self.gate0_status != "PASS":
                raise TrainingError("formal training requires Gate 0-PY PASS")
            if not self.corpus_admitted:
                raise TrainingError("formal training requires corpus admission")
            if not self.tokenizer_frozen:
                raise TrainingError("formal training requires a frozen tokenizer")

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainConfig:
    context: int = 64
    rows_per_batch: int = 4
    accumulation_steps: int = 1
    precision: str = "fp32"
    activation_checkpointing: bool = False
    max_steps: int | None = None
    log_interval: int = 1
    eval_interval: int = 0
    save_interval: int = 0
    seed: int = 0
    chunk: int = 64

    def validate(self) -> None:
        if self.accumulation_steps < 1:
            raise TrainingError("accumulation_steps must be positive")
        if self.log_interval < 1:
            raise TrainingError("log_interval must be positive")
        if self.precision not in POLICIES:
            raise TrainingError("unknown precision")
        if self.max_steps is not None and self.max_steps < 0:
            raise TrainingError("max_steps must be non-negative")


class Trainer:
    """One optimizer step at a time with explicit metrics and checkpointing."""

    def __init__(
        self,
        *,
        model: ThreeArmDecoder,
        optimizer: AdamW,
        scheduler: CosineSchedule,
        stream: PackedStream,
        config: TrainConfig,
        authorization: TrainingAuthorization,
        identity: CheckpointIdentity,
        device: torch.device | str = "cpu",
        log_path: str | Path | None = None,
        validation_stream: PackedStream | None = None,
    ):
        config.validate()
        authorization.validate()
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.stream = stream
        self.config = config
        self.authorization = authorization
        self.identity = identity
        self.device = torch.device(device)
        spec = get_policy(config.precision)
        if spec.gemm_mode in {"bf16_tc", "fp16_tc", "tf32"} and self.device.type != "cuda":
            raise TrainingError(
                f"{config.precision} requires CUDA Tensor Cores; refusing "
                f"device {self.device.type!r}"
            )
        self._backend = Backend("fp32" if config.precision == "bf16_native" else config.precision)
        self.model.to(device=self.device, dtype=self._backend.dtype)
        self.optimizer.align_dtype()
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.global_step = 0
        self.tokens_seen = 0
        self.last_metrics: dict[str, Any] = {}
        self.validation_stream = validation_stream
        if config.precision == "bf16_native" and self.device.type != "cuda":
            raise TrainingError("bf16_native requires CUDA; use bf16_simulated otherwise")

    # -- logging ----------------------------------------------------------
    def _log(self, record: dict[str, Any]) -> None:
        if not self.log_path:
            return
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    # -- batches ----------------------------------------------------------
    def _next_batch(self):
        rows = self.stream.next_batch()
        if rows is None:
            raise TrainingError("packed stream exhausted")
        tokens, segments = batch_tensors(rows)  # CPU
        labels = causal_targets_packed(tokens, segments)  # CPU, no device sync
        batch_tokens = int((segments >= 0).sum())
        supervised = supervised_token_count_packed(segments)
        return (
            tokens.to(self.device),
            segments.to(self.device),
            labels.to(self.device),
            batch_tokens,
            supervised,
        )

    def _context(self):
        if self.config.precision == "bf16_native":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return _NullContext()

    # -- steps ------------------------------------------------------------
    def _forward(self, tokens, segments, *, activation_checkpointing: bool | None = None):
        spec = self._backend.spec
        if activation_checkpointing is None:
            activation_checkpointing = self.config.activation_checkpointing
        kwargs = {
            "backend": self._backend,
            "chunk": self.config.chunk,
            "activation_checkpointing": activation_checkpointing,
        }
        if spec.selection == "replay":
            # P3: an FP32 forward fixes the discrete trajectory; the low
            # precision forward then only executes the recorded indices.
            with torch.no_grad():
                self.model(
                    tokens,
                    segments,
                    backend=Backend("fp32"),
                    chunk=self.config.chunk,
                    record_trajectory=True,
                )
                kwargs["replay_trajectory"] = self.model.trajectory
        return self.model(tokens, segments, **kwargs)

    def step(self) -> dict[str, Any]:
        if self.config.max_steps is not None and self.global_step >= self.config.max_steps:
            raise TrainingError("max_steps reached")
        self.model.train()
        self.optimizer_zero_grad()
        batch_tokens = 0
        batch_supervised = 0
        total_loss = 0.0
        with PhaseTimer() as total_timer:
            for _micro in range(self.config.accumulation_steps):
                tokens, segments, labels, micro_tokens, micro_supervised = (
                    self._next_batch()
                )
                batch_tokens += micro_tokens
                batch_supervised += micro_supervised
                with self._context():
                    logits, _ = self._forward(tokens, segments)
                    loss = causal_loss(logits, labels)
                (loss / self.config.accumulation_steps).backward()
                total_loss += float(loss.detach())
                del logits, loss
            lr = self.scheduler.advance()
            self.optimizer.step(lr)
        self.global_step += 1
        self.tokens_seen += batch_tokens
        metrics = {
            "step": self.global_step,
            "loss": total_loss / self.config.accumulation_steps,
            "lr": lr,
            "grad_norm": self.optimizer.last_grad_norm,
            "clip": self.optimizer.last_clip,
            "tokens": batch_tokens,
            "supervised_tokens": batch_supervised,
            "tokens_seen": self.tokens_seen,
            "elapsed_seconds": total_timer.elapsed,
            "tokens_per_second": batch_tokens / max(total_timer.elapsed, 1e-9),
            "peak_memory_bytes": peak_memory_bytes(self.device),
            "precision": self.config.precision,
        }
        self.last_metrics = metrics
        if self.global_step % self.config.log_interval == 0:
            self._log(metrics)
        return metrics

    def optimizer_zero_grad(self) -> None:
        for parameter in self.model.parameters():
            parameter.grad = None

    def run(self, steps: int) -> list[dict[str, Any]]:
        history = []
        for _ in range(steps):
            history.append(self.step())
        return history

    # -- evaluation -------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, rows: list[list[tuple[int | None, int]],]) -> float:
        self.model.eval()
        tokens, segments = batch_tensors(rows)  # CPU
        labels = causal_targets(tokens, segments)
        tokens = tokens.to(self.device)
        segments = segments.to(self.device)
        labels = labels.to(self.device)
        logits, _ = self._forward(tokens, segments, activation_checkpointing=False)
        return float(causal_loss(logits, labels))

    @torch.no_grad()
    def evaluate_stream(self, stream: PackedStream, batches: int) -> float:
        total = 0.0
        consumed = 0
        for _ in range(batches):
            rows = stream.next_batch()
            if rows is None:
                break
            total += self.evaluate(rows)
            consumed += 1
        if consumed == 0:
            raise TrainingError("empty validation stream")
        return total / consumed

    # -- checkpointing ----------------------------------------------------
    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        return save_checkpoint(
            path,
            identity=self.identity,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            stream=self.stream,
            global_step=self.global_step,
            tokens_seen=self.tokens_seen,
            extra=extra,
        )

    def resume(self, path: str | Path) -> dict[str, Any]:
        state = load_checkpoint(
            path,
            identity=self.identity,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            stream=self.stream,
        )
        self.global_step = int(state["global_step"])
        self.tokens_seen = int(state["tokens_seen"])
        return state


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False
