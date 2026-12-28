#!/usr/bin/env python3
"""Export formal event logs into the required metrics deliverables."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    training = []
    evaluation = []
    for arm in ("T0", "L0", "C0"):
        path = args.events_dir / f"events-formal-{arm}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["event"] == "update":
                training.append({
                    "arm": arm, "step": row["step"], "loss": row["loss"],
                    "grad_norm": row["grad_norm"], "lr": row["lr"],
                    "elapsed_seconds": row["elapsed_seconds"],
                    "tokens": row["total_tokens"],
                    "peak_allocated_bytes": row.get("peak_allocated"),
                    "peak_reserved_bytes": row.get("peak_reserved"),
                })
            elif row["event"] == "validation":
                evaluation.append({
                    "arm": arm, "step": row["step"], "milestone": row.get("milestone"),
                    "validation_loss": row["loss"], "supervised_tokens": row["supervised"],
                    "perplexity": math.exp(row["loss"]),
                })
    (args.output / "training-metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in training))
    (args.output / "evaluation-metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in evaluation))
    print(json.dumps({"training_rows": len(training), "evaluation_rows": len(evaluation)}))


if __name__ == "__main__":
    main()
