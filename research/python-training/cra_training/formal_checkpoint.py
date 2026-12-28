"""Immutable two-copy checkpoint publication for a single experiment writer.

The caller provisions separate failure domains and verifies their persistence.
Two paths on one filesystem are suitable for tests, not the formal storage gate.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .checkpoint import CheckpointError, _restore_rng, _rng_state
from .data import StreamCheckpoint
from .formal_batch import EffectiveBatchTrainer, TokenCounts
from .formal_model import FORMAL_VARIANTS

_FORMAT = "cra-formal-checkpoint-v1"
_HASH = re.compile(r"[0-9a-f]{64}")
_STEP = re.compile(r"step-([0-9]{12})")


@dataclass(frozen=True)
class CheckpointBinding:
    run_id: str
    arm: str
    variant: str
    protocol_sha256: str
    stream_sha256: str
    environment_sha256: str
    precision: str = "fp32"

    def __post_init__(self):
        if not self.run_id or self.variant != FORMAL_VARIANTS.get(self.arm) or self.precision != "fp32":
            raise CheckpointError("invalid formal run or execution policy")
        for digest in (self.protocol_sha256, self.stream_sha256, self.environment_sha256):
            if not _HASH.fullmatch(digest):
                raise CheckpointError("invalid formal checkpoint digest")


@dataclass(frozen=True)
class CheckpointProgress:
    step: int
    tokens: TokenCounts

    def __post_init__(self):
        if type(self.step) is not int or not 0 <= self.step < 10**12:
            raise CheckpointError("invalid formal checkpoint step")
        if bool(self.step) != bool(self.tokens.supervised) or (self.step == 0 and self.tokens.allocated != 0):
            raise CheckpointError("inconsistent checkpoint step and token counts")

    @property
    def name(self) -> str:
        return f"step-{self.step:012d}"


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256(handle) -> str:
    return hashlib.file_digest(handle, "sha256").hexdigest()


class CheckpointStore:
    """Publish an identical payload to two pre-existing dedicated roots.

    A checkpoint is eligible for restart only if both receipts and payloads
    agree. An interrupted first-copy publication never advances the eligible
    checkpoint; a writer must reconcile that incomplete publication before
    writing again. Restore into a fresh trainer, not the failed writer.
    """

    def __init__(self, primary: Path, replica: Path, binding: CheckpointBinding):
        primary, replica = primary.resolve(strict=True), replica.resolve(strict=True)
        if (
            not primary.is_dir() or not replica.is_dir() or primary == replica
            or primary in replica.parents or replica in primary.parents
        ):
            raise CheckpointError("checkpoint roots must be distinct non-nested directories")
        self.roots = (primary, replica)
        self.binding = binding

    def _check_trainer(self, trainer: EffectiveBatchTrainer) -> None:
        if (
            trainer.failed or trainer.model.arm != self.binding.arm
            or getattr(trainer.model, "variant", None) != self.binding.variant
            or trainer.stream.input_sha256.hex() != self.binding.stream_sha256
        ):
            raise CheckpointError("trainer is failed or does not match the checkpoint binding")

    @staticmethod
    def _check_progress(trainer: EffectiveBatchTrainer, progress: CheckpointProgress) -> None:
        stream = trainer.stream
        corpus = sum(len(stream.documents[index]) for index in stream.order[:stream.document])
        corpus += stream.offset + int(stream.offset > 0)
        supervised = corpus - stream.document - int(stream.offset > 0)
        # Every update is full except the final tail update, which may consume
        # fewer than accumulation*rows complete packed rows.  Bound the
        # allocated count by the full-update envelope instead of assuming a
        # constant microbatch size at the stream end.
        full = trainer.accumulation_steps * stream.packing.rows_per_batch * stream.packing.context
        allocated = progress.tokens.allocated
        if not ((progress.step - 1) * full < allocated <= progress.step * full) or allocated % stream.packing.context:
            raise CheckpointError("checkpoint counters disagree with the trainer cursor or step")
        if (
            trainer.optimizer.step_count != progress.step or trainer.scheduler.step != progress.step
            or (progress.tokens.corpus, progress.tokens.supervised) != (corpus, supervised)
        ):
            raise CheckpointError("checkpoint counters disagree with the trainer cursor or step")

    def save_trainer(self, trainer: EffectiveBatchTrainer, progress: CheckpointProgress) -> str:
        self._check_trainer(trainer)
        self._check_progress(trainer, progress)
        training_state = {
            "model": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict(),
            "sampler": trainer.stream.checkpoint().to_json(),
            "rng": _rng_state(),
        }
        return self._publish(progress, training_state)

    def restore_trainer(self, trainer: EffectiveBatchTrainer, step: int | None = None) -> CheckpointProgress:
        self._check_trainer(trainer)
        self._check_progress(trainer, CheckpointProgress(0, TokenCounts(0, 0, 0, 0)))
        progress, training_state = self.latest() if step is None else self.load(step)
        state = trainer.model.state_dict()
        saved = training_state["model"]
        if saved.keys() != state.keys() or any(
            tensor.shape != state[name].shape or tensor.dtype != state[name].dtype
            for name, tensor in saved.items()
        ):
            raise CheckpointError("formal model parameter layout or dtype mismatch")
        try:
            trainer.model.load_state_dict(saved, strict=True)
            trainer.optimizer.load_state_dict(training_state["optimizer"])
            trainer.scheduler.load_state_dict(training_state["scheduler"])
            trainer.stream.restore(StreamCheckpoint.from_json(training_state["sampler"]))
            self._check_progress(trainer, progress)
            trainer._check_state()
            _restore_rng(training_state["rng"])
        except BaseException:
            trainer.failed = True
            raise
        return progress

    def _steps(self, root: Path) -> set[int]:
        return {
            int(match[1]) for path in root.iterdir()
            if (match := _STEP.fullmatch(path.name)) is not None
        }

    def _publish(self, progress: CheckpointProgress, training_state: dict[str, Any]) -> str:
        first, second = (self._steps(root) for root in self.roots)
        if first != second:
            raise CheckpointError("incomplete publication; reconcile the two stores")
        if first:
            previous, receipt = self._read_metadata(max(first))
            for root in self.roots:
                with (root / previous.name / "state.pt").open("rb") as handle:
                    if _sha256(handle) != receipt["payload_sha256"]:
                        raise CheckpointError("previous checkpoint payload checksum mismatch")
            if progress.step <= previous.step or any(
                new <= old for new, old in zip(asdict(progress.tokens).values(), asdict(previous.tokens).values())
            ):
                raise CheckpointError("checkpoint progress must increase")
        metadata = {"format": _FORMAT, "binding": asdict(self.binding), "progress": asdict(progress)}
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=self.roots[0]) as left:
            with tempfile.TemporaryDirectory(prefix=".stage-", dir=self.roots[1]) as right:
                stages = (Path(left), Path(right))
                left_payload = stages[0] / "state.pt"
                with left_payload.open("xb") as handle:
                    torch.save({**metadata, "training_state": training_state}, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                with left_payload.open("rb") as source, (stages[1] / "state.pt").open("xb") as target:
                    digest = _sha256(source)
                    source.seek(0)
                    shutil.copyfileobj(source, target)
                    target.flush()
                    os.fsync(target.fileno())
                with (stages[1] / "state.pt").open("rb") as replica:
                    if _sha256(replica) != digest:
                        raise CheckpointError("replica checksum mismatch before publication")
                receipt = {**metadata, "payload_sha256": digest}
                for stage in stages:
                    with (stage / "receipt.json").open("x", encoding="utf-8") as handle:
                        json.dump(receipt, handle, sort_keys=True)
                        handle.write("\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    _fsync_directory(stage)
                for stage, root in zip(stages, self.roots):
                    stage.rename(root / progress.name)
                    _fsync_directory(root)
        return digest

    def _read_metadata(self, step: int) -> tuple[CheckpointProgress, dict[str, Any]]:
        if type(step) is not int or not 0 <= step < 10**12:
            raise CheckpointError("invalid restore step")
        receipts = []
        for root in self.roots:
            try:
                receipt = json.loads((root / f"step-{step:012d}" / "receipt.json").read_text())
            except (OSError, ValueError) as exc:
                raise CheckpointError("checkpoint receipt missing or invalid") from exc
            receipts.append(receipt)
        receipt = receipts[0]
        if receipt != receipts[1]:
            raise CheckpointError("checkpoint receipts disagree")
        if not isinstance(receipt, dict) or set(receipt) != {"format", "binding", "progress", "payload_sha256"}:
            raise CheckpointError("unknown checkpoint receipt")
        if receipt["format"] != _FORMAT or receipt["binding"] != asdict(self.binding):
            raise CheckpointError("checkpoint binding mismatch")
        digest = receipt["payload_sha256"]
        if not isinstance(digest, str) or not _HASH.fullmatch(digest):
            raise CheckpointError("invalid checkpoint payload digest")
        progress = receipt["progress"]
        try:
            result = CheckpointProgress(progress["step"], TokenCounts(**progress["tokens"]))
        except (KeyError, TypeError, RuntimeError) as exc:
            raise CheckpointError("invalid checkpoint progress") from exc
        if result.step != step or asdict(result) != progress:
            raise CheckpointError("checkpoint progress mismatch")
        return result, receipt

    def inspect_replicas(self, step: int, *, expected_sha256: str | None = None) -> dict[str, bool]:
        """Identify intact payloads without promoting a lone copy to latest.

        If a receipt itself is lost, require the digest from an independent
        publication record rather than trusting the surviving receipt alone.
        """
        if expected_sha256 is None:
            progress, receipt = self._read_metadata(step)
            expected_sha256 = receipt["payload_sha256"]
            name = progress.name
        else:
            if type(step) is not int or not 0 <= step < 10**12 or not _HASH.fullmatch(expected_sha256):
                raise CheckpointError("invalid inspection step or digest")
            name = f"step-{step:012d}"
        result = {}
        for label, root in zip(("primary", "replica"), self.roots):
            try:
                with (root / name / "state.pt").open("rb") as handle:
                    valid = _sha256(handle) == expected_sha256
            except OSError:
                valid = False
            result[label] = valid
        return result

    def load(self, step: int) -> tuple[CheckpointProgress, dict[str, Any]]:
        progress, receipt = self._read_metadata(step)
        digest = receipt["payload_sha256"]
        left, right = (root / progress.name / "state.pt" for root in self.roots)
        try:
            with left.open("rb") as source, right.open("rb") as replica:
                if _sha256(source) != digest or _sha256(replica) != digest:
                    raise CheckpointError("checkpoint payload checksum mismatch")
                source.seek(0)
                payload = torch.load(source, map_location="cpu", weights_only=True)
        except OSError as exc:
            raise CheckpointError("checkpoint payload is unavailable") from exc
        metadata = {key: receipt[key] for key in ("format", "binding", "progress")}
        if (
            not isinstance(payload, dict) or set(payload) != {*metadata, "training_state"}
            or any(payload[key] != value for key, value in metadata.items())
            or not isinstance(payload["training_state"], dict)
        ):
            raise CheckpointError("checkpoint payload metadata mismatch")
        return progress, payload["training_state"]

    def current_receipt(self) -> tuple[CheckpointProgress, str]:
        """Verify the latest two-copy receipt and hashes without loading tensors."""
        progress, receipt = self._read_metadata(self._latest_step())
        if not all(self.inspect_replicas(progress.step, expected_sha256=receipt["payload_sha256"]).values()):
            raise CheckpointError("checkpoint payload checksum mismatch")
        return progress, receipt["payload_sha256"]

    def _latest_step(self) -> int:
        left, right = (self._steps(root) for root in self.roots)
        common = left & right
        if not common:
            raise CheckpointError("no two-copy checkpoint available")
        return max(common)

    def latest(self) -> tuple[CheckpointProgress, dict[str, Any]]:
        return self.load(self._latest_step())
