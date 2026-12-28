#!/usr/bin/env python3
"""Assemble the machine-readable real-data acceptance report from event logs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

ARMS = ("T0", "L0", "C0")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(rows: list[dict]) -> dict:
    updates = [row for row in rows if row["event"] == "update"]
    evals = [row for row in rows if row["event"] == "validation"]
    stops = [row for row in rows if row["event"] == "stopped"]
    starts = [row for row in rows if row["event"] == "start"]
    elapsed = sum(row["elapsed_seconds"] for row in updates)
    corpus = updates[-1]["total_tokens"]["corpus"] if updates else 0
    supervised = updates[-1]["total_tokens"]["supervised"] if updates else 0
    return {
        "updates": len(updates),
        "starts": [row["pid"] for row in starts],
        "loss_first": updates[0]["loss"] if updates else None,
        "loss_last": updates[-1]["loss"] if updates else None,
        "loss_min": min((row["loss"] for row in updates), default=None),
        "nonfinite_losses": sum(1 for row in updates if not math.isfinite(row["loss"])),
        "grad_norm_last": updates[-1]["grad_norm"] if updates else None,
        "grad_norm_max": max((row["grad_norm"] for row in updates), default=None),
        "lr_last": updates[-1]["lr"] if updates else None,
        "corpus_tokens": corpus,
        "supervised_tokens": supervised,
        "non_padding_tokens": updates[-1]["total_tokens"]["non_padding"] if updates else 0,
        "allocated_positions": updates[-1]["total_tokens"]["allocated"] if updates else 0,
        "update_seconds": elapsed,
        "corpus_tokens_per_second": corpus / elapsed if elapsed else None,
        "peak_allocated_bytes": max((row.get("peak_allocated", 0) for row in updates), default=0),
        "peak_reserved_bytes": max((row.get("peak_reserved", 0) for row in updates), default=0),
        "validations": evals,
        "stops": stops,
    }


def checkpoint_pair(root: Path, arm: str, first: int, last: int) -> dict:
    a = torch.load(root / f"step-{first:012d}" / "state.pt", map_location="cpu", weights_only=True)
    b = torch.load(root / f"step-{last:012d}" / "state.pt", map_location="cpu", weights_only=True)
    if a["binding"]["arm"] != arm or b["binding"]["arm"] != arm:
        raise SystemExit(f"{arm}: mirror binding mismatch")
    weights = max(float((b["training_state"]["model"][name] - a["training_state"]["model"][name]).abs().max())
                  for name in a["training_state"]["model"])
    moments = [t for key in ("first", "second") for t in b["training_state"]["optimizer"][key].values()]
    return {
        "first_step": a["progress"]["step"],
        "last_step": b["progress"]["step"],
        "weights_max_abs_change": weights,
        "moments_finite": all(bool(torch.isfinite(t).all()) for t in moments),
        "moments_nonzero": any(float(t.abs().max()) > 0 for t in moments),
        "scheduler_step": b["training_state"]["scheduler"]["step"],
        "optimizer_step": b["training_state"]["optimizer"]["step"],
        "tokens": b["progress"]["tokens"],
        "rng_present": set(b["training_state"]["rng"]) >= {"python", "torch_cpu", "torch_cuda"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--mirror-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", action="append", required=True)
    args = parser.parse_args()
    report = {"stages": {}}
    for stage in args.stage:
        stage_rows = {}
        for arm in ARMS:
            rows = load(args.evidence / f"events-{stage}-{arm}.jsonl")
            summary = summarize(rows)
            steps = [row["step"] for row in rows if row["event"] == "checkpoint"]
            first, last = min(steps), max(steps)
            pair = checkpoint_pair(args.mirror_root / f"cra-v1-three-arm.{stage}.{arm}", arm, first, last)
            if stage == "smoke10" and summary["updates"] != 10:
                raise SystemExit(f"{stage} {arm}: expected 10 updates")
            if stage == "soak100" and summary["updates"] != 100:
                raise SystemExit(f"{stage} {arm}: expected 100 updates")
            if stage == "soak100" and len(summary["starts"]) != 2:
                raise SystemExit(f"{stage} {arm}: expected a restart")
            if stage == "soak100" and summary["starts"][0] == summary["starts"][1]:
                raise SystemExit(f"{stage} {arm}: restart pid did not change")
            stage_rows[arm] = {"summary": summary, "checkpoint_pair": pair}
        report["stages"][stage] = stage_rows
    report["status"] = "PASS"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "stages": {k: list(v) for k, v in report["stages"].items()}}))


if __name__ == "__main__":
    main()
