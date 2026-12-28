"""Versioned experiment manifest and Gate 0-PY ledger.

The manifest is the single frozen description of a training run: arms, data
hash, tokenizer hash, evaluation protocol, budget and checkpoint ladder.  The
Gate 0-PY ledger keeps PASS / FAIL / PARTIAL / BLOCKED / NOT_RUN per item; an
item never becomes PASS by absence of evidence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

GATE_ITEMS = (
    "frozen_cra_math",
    "three_arm_gpu_forward_backward",
    "formal_45m_forward_backward",
    "adamw_multistep_and_full_restore",
    "causal_document_batch_isolation",
    "numerical_and_resource_health",
    "formal_corpus_admission",
    "tokenizer_frozen",
    "validation_set_frozen",
    "protocol_and_budget_frozen",
    "formal_spec_throughput_and_memory",
    "training_resource_authorization",
)

GATE_STATES = {"PASS", "FAIL", "PARTIAL", "BLOCKED", "NOT_RUN"}


class ManifestError(RuntimeError):
    pass


@dataclass
class GateLedger:
    items: dict[str, dict[str, str]] = field(default_factory=dict)

    def set(self, item: str, state: str, evidence: str) -> None:
        if item not in GATE_ITEMS:
            raise ManifestError(f"unknown Gate 0-PY item {item!r}")
        if state not in GATE_STATES:
            raise ManifestError(f"unknown gate state {state!r}")
        self.items[item] = {"state": state, "evidence": evidence}

    def all_pass(self) -> bool:
        return all(
            self.items.get(item, {}).get("state") == "PASS" for item in GATE_ITEMS
        )

    def missing(self) -> list[str]:
        return [item for item in GATE_ITEMS if item not in self.items]

    def to_json(self) -> dict[str, Any]:
        return {
            "items": {
                item: self.items.get(item, {"state": "NOT_RUN", "evidence": ""})
                for item in GATE_ITEMS
            },
            "all_pass": self.all_pass(),
        }


@dataclass(frozen=True)
class CheckpointLadder:
    tokens: tuple[int, ...] = (
        1_000_000,
        4_000_000,
        8_000_000,
        16_000_000,
        32_000_000,
        64_000_000,
        128_000_000,
        268_435_456,
    )

    def validate(self) -> None:
        if list(self.tokens) != sorted(set(self.tokens)) or self.tokens[-1] <= 0:
            raise ManifestError("checkpoint ladder must be strictly increasing")


@dataclass
class TrainingManifest:
    name: str
    profile: str
    arms: tuple[str, ...]
    seed: int
    corpus_manifest_sha256: str
    tokenizer_sha256: str
    evaluation_protocol: str
    data_stream_sha256: str
    total_tokens_per_arm: int = 268_435_456
    checkpoint_ladder: CheckpointLadder = field(default_factory=CheckpointLadder)
    frozen: bool = False
    notes: str = ""

    def validate(self) -> None:
        if self.profile not in {"same_backbone", "param_matched"}:
            raise ManifestError("unknown profile")
        if tuple(self.arms) != ("T0", "L0", "C0"):
            raise ManifestError("all three arms required")
        for value in (self.corpus_manifest_sha256, self.tokenizer_sha256, self.data_stream_sha256):
            if len(value) != 64:
                raise ManifestError("manifest hashes must be 64 hex characters")
        self.checkpoint_ladder.validate()
        if self.total_tokens_per_arm <= 0:
            raise ManifestError("token budget must be positive")

    def freeze(self) -> str:
        self.validate()
        self.frozen = True
        return self.sha256()

    def sha256(self) -> str:
        payload = self.to_json()
        payload.pop("frozen", None)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["arms"] = list(self.arms)
        payload["checkpoint_ladder"] = list(self.checkpoint_ladder.tokens)
        return payload

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "TrainingManifest":
        ladder = raw.get("checkpoint_ladder", CheckpointLadder().tokens)
        manifest = cls(
            name=str(raw["name"]),
            profile=str(raw["profile"]),
            arms=tuple(str(item) for item in raw["arms"]),
            seed=int(raw["seed"]),
            corpus_manifest_sha256=str(raw["corpus_manifest_sha256"]),
            tokenizer_sha256=str(raw["tokenizer_sha256"]),
            evaluation_protocol=str(raw["evaluation_protocol"]),
            data_stream_sha256=str(raw["data_stream_sha256"]),
            total_tokens_per_arm=int(raw["total_tokens_per_arm"]),
            checkpoint_ladder=CheckpointLadder(tuple(int(item) for item in ladder)),
            frozen=bool(raw.get("frozen", False)),
            notes=str(raw.get("notes", "")),
        )
        manifest.validate()
        return manifest


def save_manifest(path: str | Path, manifest: TrainingManifest) -> None:
    manifest.validate()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest.to_json(), indent=2, sort_keys=True) + "\n")


def load_manifest(path: str | Path) -> TrainingManifest:
    return TrainingManifest.from_json(json.loads(Path(path).read_text()))
