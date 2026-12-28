#!/usr/bin/env python3
"""Summarize training event logs without altering any checkpoint or metric."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [row for path in args.events for row in load(path)]
    updates = [row for row in rows if row["event"] == "update"]
    validations = [row for row in rows if row["event"] == "validation"]
    stops = [row for row in rows if row["event"] == "stopped"]
    checkpoints = [row for row in rows if row["event"] == "checkpoint"]
    losses = [row["loss"] for row in updates if math.isfinite(row["loss"])]
    elapsed = sum(row["elapsed_seconds"] for row in updates)
    corpus = updates[-1]["total_tokens"]["corpus"] if updates else 0
    supervised = updates[-1]["total_tokens"]["supervised"] if updates else 0
    summary = {
        "updates": len(updates),
        "first_step": updates[0]["step"] if updates else None,
        "last_step": updates[-1]["step"] if updates else None,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "loss_mean": sum(losses) / len(losses) if losses else None,
        "nonfinite_losses": sum(1 for row in updates if not math.isfinite(row["loss"])),
        "grad_norm_last": updates[-1]["grad_norm"] if updates else None,
        "grad_norm_max": max((row["grad_norm"] for row in updates), default=None),
        "lr_first": updates[0]["lr"] if updates else None,
        "lr_last": updates[-1]["lr"] if updates else None,
        "corpus_tokens": corpus,
        "supervised_tokens": supervised,
        "update_seconds": elapsed,
        "corpus_tokens_per_second": corpus / elapsed if elapsed else None,
        "peak_allocated_bytes": max((row.get("peak_allocated", 0) for row in updates), default=0),
        "peak_reserved_bytes": max((row.get("peak_reserved", 0) for row in updates), default=0),
        "validations": [
            {"step": row["step"], "milestone": row.get("milestone"), "loss": row["loss"],
             "supervised": row["supervised"], "status": row.get("status", "PASS")}
            for row in validations
        ],
        "checkpoints": [{"step": row["step"], "sha256": row["sha256"]} for row in checkpoints],
        "stops": [{"step": row.get("step"), "reached": row.get("reached"), "paused": row.get("paused"),
                   "corpus_tokens": row.get("tokens", {}).get("corpus")} for row in stops],
        "wall_seconds": stops[-1]["elapsed_seconds"] if stops else None,
    }
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
