"""Width-8 mixed-precision policies for the eager CPU decoder oracle."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import torch


_LR = 1.0e-4
_BETA1 = 0.9
_BETA2 = 0.95
_EPSILON = 1.0e-8
_DECAY = 0.1
_MAX_GRAD_NORM = 1.0
_PairHistory = list[list[tuple[int, int]]]


def _parse_forced_pairs(raw: Any, sample_lengths: list[int]) -> list[_PairHistory]:
    if not isinstance(raw, list) or len(raw) != len(sample_lengths):
        raise ValueError("forced_pairs must contain one ledger per sample")
    schedule: list[_PairHistory] = []
    for sample, length in zip(raw, sample_lengths):
        if not isinstance(sample, list):
            raise ValueError("each forced_pairs sample ledger must be a list of reads")
        ledger: _PairHistory = []
        for read in sample:
            if not isinstance(read, list):
                raise ValueError("each forced_pairs read must be a list of pairs")
            pairs: list[tuple[int, int]] = []
            for pair in read:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(type(index) is not int or not 0 <= index < length for index in pair)
                ):
                    raise ValueError("each forced pair must contain two in-bounds row indices")
                left, right = pair
                pairs.append((left, right))
            ledger.append(pairs)
        schedule.append(ledger)
    # The shared replay primitive checks pair cap, distinct ordered pairs,
    # no self-pairs, and membership in each read's same-segment causal prefix.
    return schedule


@torch.no_grad()
def _adamw_step(
    leaves: dict[str, torch.Tensor], gradients: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """Apply one FP32 step from zero moments without changing the input leaves."""
    names = sorted(leaves)
    norm = torch.linalg.vector_norm(torch.cat([gradients[name].reshape(-1) for name in names]))
    if not torch.isfinite(norm).item():
        raise ValueError("non-finite AdamW gradient norm")
    clip = _MAX_GRAD_NORM / norm.clamp_min(_MAX_GRAD_NORM)
    weights, first, second = [], [], []
    for name in names:
        leaf = leaves[name]
        grad = gradients[name] * clip
        m = grad * (1.0 - _BETA1)
        v = (grad * (1.0 - _BETA2)) * grad
        corrected_m = m / (1.0 - _BETA1)
        corrected_v = v / (1.0 - _BETA2)
        decayed = leaf * (1.0 - _LR * _DECAY) if leaf.ndim == 2 else leaf
        updated = decayed - _LR * corrected_m / (corrected_v.sqrt() + _EPSILON)
        weights.extend(updated.reshape(-1).tolist())
        first.extend(m.reshape(-1).tolist())
        second.extend(v.reshape(-1).tolist())
    return {"norm": norm.item(), "clip": clip.item(), "weights": weights, "first": first, "second": second}


def evaluate(raw: Any, decoder: ModuleType) -> dict[str, Any]:
    envelope = isinstance(raw, dict) and ("case" in raw or "forced_pairs" in raw)
    if envelope and set(raw) != {"case", "forced_pairs"}:
        raise ValueError("mixed envelope keys must be case, forced_pairs")
    arm, config, batch, raw_leaves = decoder._read_case(raw["case"] if envelope else raw)
    if config["width"] != 8:
        raise ValueError("mixed decoder oracle requires width 8")
    targets = decoder._targets(batch)
    leaves = decoder._make_leaves(raw_leaves, torch.float32)
    forced = _parse_forced_pairs(raw["forced_pairs"], [len(sample) for sample in batch]) if envelope else None

    # Capture P3's complete schedule in a separate full FP32 decoder pass,
    # including states from earlier blocks. Only integer pairs cross the boundary.
    with torch.no_grad():
        fp32_pairs = decoder._forward(leaves, arm, config, batch)[1]

    def run_bf16(schedule: list[_PairHistory] | None = None) -> dict[str, Any]:
        result, gradients = decoder._evaluate_leaves(
            leaves, arm, config, batch, targets,
            linear=decoder._CRA_FIXED.bf16_projection, forced_pairs=schedule,
        )
        result["adamw"] = _adamw_step(leaves, gradients)
        return result

    result = {"bf16": run_bf16(), "p3": run_bf16(fp32_pairs), "fp32_pairs": fp32_pairs}
    if forced is not None:
        result["fixed"] = run_bf16(forced)
    return result
