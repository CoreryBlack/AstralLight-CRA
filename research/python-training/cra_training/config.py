"""Frozen three-arm model configurations for the Python research backend.

The values mirror ``crates/cra-models/src/lib.rs`` (``Config::CANDIDATE_45M``)
and the capacity control recorded in ``experiments/reports/readiness-audit.md``
(R1).  Nothing here may be changed without a new protocol revision.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

#: Arms of CRA-EXP-001.
ARM_TRANSFORMER = "T0"
ARM_LOOP = "L0"
ARM_CRA = "C0"
ARMS: tuple[str, ...] = (ARM_TRANSFORMER, ARM_LOOP, ARM_CRA)


class ConfigError(ValueError):
    """Raised when a configuration violates the frozen decoder contract."""


@dataclass(frozen=True)
class ModelConfig:
    """Decoder shape shared by all arms; ``ffn`` may differ per profile."""

    width: int
    heads: int
    ffn: int
    blocks: int
    vocab: int
    context: int
    selected: tuple[int, int, int]
    relation: int
    slot_width: int
    slots: int
    shortlist: int
    pair_cap: int
    rounds: int

    @property
    def head_width(self) -> int:
        return self.width // self.heads

    def validate(self) -> None:
        if (
            self.width <= 0
            or self.width > 1024
            or self.heads <= 0
            or self.width % self.heads != 0
            or (self.width // self.heads) % 2 != 0
            or not 1 <= self.ffn <= 4096
            or not 3 <= self.blocks <= 24
            or not 2 <= self.vocab <= 32768
            or not 1 <= self.context <= 1024
            or self.selected[0] == 0
            or self.selected[2] > self.blocks
            or any(left >= right for left, right in zip(self.selected, self.selected[1:]))
            or not 1 <= self.relation <= 128
            or not 1 <= self.slot_width <= 128
            or not 1 <= self.slots <= 16
            or not 1 <= self.shortlist <= 32
            or not 1 <= self.pair_cap <= 128
            or not 1 <= self.rounds <= 8
        ):
            raise ConfigError("invalid decoder configuration")

    def to_json(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "heads": self.heads,
            "ffn": self.ffn,
            "blocks": self.blocks,
            "vocab": self.vocab,
            "context": self.context,
            "selected": list(self.selected),
            "relation": self.relation,
            "slot_width": self.slot_width,
            "slots": self.slots,
            "shortlist": self.shortlist,
            "pair_cap": self.pair_cap,
            "rounds": self.rounds,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "ModelConfig":
        selected = raw["selected"]
        if not isinstance(selected, list) or len(selected) != 3:
            raise ConfigError("selected must contain three layer numbers")
        config = cls(
            width=int(raw["width"]),
            heads=int(raw["heads"]),
            ffn=int(raw["ffn"]),
            blocks=int(raw["blocks"]),
            vocab=int(raw["vocab"]),
            context=int(raw["context"]),
            selected=(int(selected[0]), int(selected[1]), int(selected[2])),
            relation=int(raw["relation"]),
            slot_width=int(raw["slot_width"]),
            slots=int(raw["slots"]),
            shortlist=int(raw["shortlist"]),
            pair_cap=int(raw["pair_cap"]),
            rounds=int(raw["rounds"]),
        )
        config.validate()
        return config


#: Candidate 45M backbone (width profile A).
CANDIDATE_45M = ModelConfig(
    width=512,
    heads=8,
    ffn=1536,
    blocks=12,
    vocab=8192,
    context=1024,
    selected=(4, 8, 12),
    relation=32,
    slot_width=64,
    slots=3,
    shortlist=8,
    pair_cap=16,
    rounds=2,
)

#: Capacity control: only C0's FFN narrows to 1,344.
PARAM_MATCHED_C0_FFN = 1344


class Profile(str):
    """Named experiment profile; profiles are never pooled."""

    SAME_BACKBONE = "same_backbone"
    PARAM_MATCHED = "param_matched"


def config_for(arm: str, profile: str = Profile.SAME_BACKBONE) -> ModelConfig:
    """Return the frozen configuration for ``arm`` under ``profile``.

    ``same_backbone`` keeps FFN 1,536 for every arm (C0 has +8.11 % parameters).
    ``param_matched`` narrows only C0's FFN to 1,344 (C0 has +0.2623 %).
    T0/L0 are identical in both profiles.
    """

    if arm not in ARMS:
        raise ConfigError(f"unknown arm {arm!r}")
    if profile == Profile.SAME_BACKBONE:
        return CANDIDATE_45M
    if profile == Profile.PARAM_MATCHED:
        if arm == ARM_CRA:
            return replace(CANDIDATE_45M, ffn=PARAM_MATCHED_C0_FFN)
        return CANDIDATE_45M
    raise ConfigError(f"unknown profile {profile!r}")


def selected_layers(config: ModelConfig) -> frozenset[int]:
    return frozenset(config.selected)


def is_cra_block(config: ModelConfig, arm: str, block: int) -> bool:
    return arm == ARM_CRA and block in selected_layers(config)


def executions(config: ModelConfig, arm: str, block: int) -> int:
    if arm == ARM_LOOP and block in selected_layers(config):
        return 2
    return 1
