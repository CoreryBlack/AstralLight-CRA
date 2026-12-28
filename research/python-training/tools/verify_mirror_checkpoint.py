#!/usr/bin/env python3
"""Inspect an independent-mirror checkpoint pair without a training process."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def load(root: Path, step: int) -> dict:
    payload = torch.load(root / f"step-{step:012d}" / "state.pt", map_location="cpu", weights_only=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-root", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--step", type=int, action="append", required=True)
    args = parser.parse_args()
    assert len(args.step) >= 2
    first, last = sorted(args.step)[0], sorted(args.step)[-1]
    a, b = load(args.mirror_root, first), load(args.mirror_root, last)
    for payload in (a, b):
        if payload["binding"]["arm"] != args.arm:
            raise SystemExit("arm binding mismatch")
    weights_a, weights_b = a["training_state"]["model"], b["training_state"]["model"]
    if set(weights_a) != set(weights_b):
        raise SystemExit("model layout mismatch")
    changed = max(float((weights_b[name] - weights_a[name]).abs().max()) for name in weights_a)
    finite_weights = all(bool(torch.isfinite(tensor).all()) for tensor in weights_b.values())
    moments = [tensor for key in ("first", "second") for tensor in b["training_state"]["optimizer"][key].values()]
    finite_moments = all(bool(torch.isfinite(tensor).all()) for tensor in moments)
    nonzero_moments = any(float(tensor.abs().max()) > 0 for tensor in moments)
    scheduler = b["training_state"]["scheduler"]
    sampler = b["training_state"]["sampler"]
    result = {
        "arm": args.arm,
        "first_step": a["progress"]["step"],
        "last_step": b["progress"]["step"],
        "weights_max_abs_change": changed,
        "weights_finite": finite_weights,
        "moments_finite": finite_moments,
        "moments_nonzero": nonzero_moments,
        "scheduler_step_last": scheduler["step"],
        "optimizer_step_last": b["training_state"]["optimizer"]["step"],
        "sampler_last": {key: sampler[key] for key in ("document", "offset")},
        "tokens_last": b["progress"]["tokens"],
        "rng_present": set(b["training_state"]["rng"]) >= {"python", "torch_cpu", "torch_cuda"},
    }
    if not (changed > 0 and finite_weights and finite_moments and nonzero_moments):
        raise SystemExit("checkpoint pair failed basic update checks")
    if scheduler["step"] != b["progress"]["step"] or b["training_state"]["optimizer"]["step"] != b["progress"]["step"]:
        raise SystemExit("scheduler or optimizer step disagrees with progress")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
