"""Complete training checkpoint save/restore.

A checkpoint is only considered complete when it carries model weights, AdamW
state, scheduler state, sampler cursor, all RNG streams, precision policy, data
and tokenizer hashes, model configuration and the source revision.  Restoring
weights alone is explicitly not a training resume.  Writes are atomic and each
file is accompanied by a SHA-256 sidecar.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .data import PackedStream, StreamCheckpoint
from .optimizer import AdamW, CosineSchedule

FORMAT = "cra-python-training-checkpoint-v1"


class CheckpointError(RuntimeError):
    pass


@dataclass(frozen=True)
class CheckpointIdentity:
    run_name: str
    arm: str
    config: ModelConfig
    precision: str
    data_sha256: str
    tokenizer_sha256: str
    source_revision: str
    torch_version: str

    def to_json(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "arm": self.arm,
            "config": self.config.to_json(),
            "precision": self.precision,
            "data_sha256": self.data_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "source_revision": self.source_revision,
            "torch_version": self.torch_version,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "CheckpointIdentity":
        return cls(
            run_name=str(raw["run_name"]),
            arm=str(raw["arm"]),
            config=ModelConfig.from_json(raw["config"]),
            precision=str(raw["precision"]),
            data_sha256=str(raw["data_sha256"]),
            tokenizer_sha256=str(raw["tokenizer_sha256"]),
            source_revision=str(raw["source_revision"]),
            torch_version=str(raw["torch_version"]),
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state:
        if not torch.cuda.is_available():
            raise CheckpointError("checkpoint contains CUDA RNG but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    path: str | Path,
    *,
    identity: CheckpointIdentity,
    model: torch.nn.Module,
    optimizer: AdamW,
    scheduler: CosineSchedule,
    stream: PackedStream,
    global_step: int,
    tokens_seen: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a complete checkpoint atomically and return its path."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "identity": identity.to_json(),
        "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "sampler": stream.checkpoint().to_json(),
        "rng": _rng_state(),
        "global_step": int(global_step),
        "tokens_seen": int(tokens_seen),
        "extra": extra or {},
    }
    descriptor, temporary = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, target)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    digest = _sha256_file(target)
    target.with_suffix(target.suffix + ".sha256").write_text(f"{digest}  {target.name}\n")
    return target


def load_checkpoint(
    path: str | Path,
    *,
    identity: CheckpointIdentity,
    model: torch.nn.Module,
    optimizer: AdamW,
    scheduler: CosineSchedule,
    stream: PackedStream,
) -> dict[str, Any]:
    """Restore a complete checkpoint; reject any identity or layout mismatch."""

    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if payload.get("format") != FORMAT:
        raise CheckpointError("unknown checkpoint format")
    stored_identity = CheckpointIdentity.from_json(payload["identity"])
    if stored_identity != identity:
        raise CheckpointError("checkpoint identity mismatch")
    sidecar = source.with_suffix(source.suffix + ".sha256")
    if sidecar.exists():
        expected = sidecar.read_text().split()[0]
        actual = _sha256_file(source)
        if expected != actual:
            raise CheckpointError("checkpoint checksum mismatch")

    state = model.state_dict()
    saved = payload["model"]
    if set(saved) != set(state):
        raise CheckpointError("model parameter layout mismatch")
    for name, tensor in saved.items():
        if tuple(tensor.shape) != tuple(state[name].shape):
            raise CheckpointError(f"model tensor shape mismatch: {name}")
    model.load_state_dict(saved, strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    stream.restore(StreamCheckpoint.from_json(payload["sampler"]))
    _restore_rng(payload["rng"])
    return {
        "global_step": int(payload["global_step"]),
        "tokens_seen": int(payload["tokens_seen"]),
        "extra": payload.get("extra", {}),
    }
