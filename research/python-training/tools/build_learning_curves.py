#!/usr/bin/env python3
"""Build learning-curve CSVs and simple SVGs from formal event logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("T0", "L0", "C0")
COLORS = {"T0": "#1f77b4", "L0": "#2ca02c", "C0": "#d62728"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cumulative_training_seconds(rows: list[dict], step: int) -> float:
    return sum(row["elapsed_seconds"] for row in rows if row["event"] == "update" and row["step"] <= step)


def svg(points: dict[str, list[tuple[float, float]]], xlabel: str, ylabel: str, path: Path) -> None:
    width, height, pad = 720, 420, 56
    xs = [x for series in points.values() for x, _ in series]
    ys = [y for series in points.values() for _, y in series]
    if not xs or not ys:
        return
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1
    if ymax == ymin:
        ymax = ymin + 1
    def sx(value: float) -> float:
        return pad + (value - xmin) / (xmax - xmin) * (width - 2 * pad)
    def sy(value: float) -> float:
        return height - pad - (value - ymin) / (ymax - ymin) * (height - 2 * pad)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#333"/>',
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#333"/>',
             f'<text x="{width/2}" y="{height-14}" text-anchor="middle" font-size="13">{xlabel}</text>',
             f'<text x="14" y="{height/2}" transform="rotate(-90 14 {height/2})" text-anchor="middle" font-size="13">{ylabel}</text>']
    for index, arm in enumerate(ARMS):
        series = points.get(arm, [])
        if not series:
            continue
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in series)
        parts.append(f'<polyline fill="none" stroke="{COLORS[arm]}" stroke-width="2" points="{coords}"/>')
        parts.append(f'<text x="{width-pad-10}" y="{pad+16*(index+1)}" fill="{COLORS[arm]}" font-size="13" text-anchor="end">{arm}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flops-estimate", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    flops_per_token = {}
    if args.flops_estimate:
        estimate = json.loads(args.flops_estimate.read_text())
        flops_per_token = {arm: estimate["arms"][arm]["estimated_training_flops_per_token_6N"] for arm in ARMS}
    curves = {arm: load(args.events_dir / f"events-formal-{arm}.jsonl") for arm in ARMS}
    val_tokens, val_seconds, val_flops, train_tokens = {}, {}, {}, {}
    rows_out = []
    for arm, rows in curves.items():
        evals = [row for row in rows if row["event"] == "validation"]
        val_tokens[arm] = [(row["step"] * 0, row["loss"]) for row in []]  # replaced below
        points, seconds, flops_points, training = [], [], [], []
        for row in evals:
            tokens = next((u["total_tokens"]["corpus"] for u in rows
                           if u["event"] == "update" and u["step"] == row["step"]), 0)
            elapsed = cumulative_training_seconds(rows, row["step"])
            points.append((tokens, row["loss"]))
            seconds.append((elapsed, row["loss"]))
            estimated_flops = tokens * flops_per_token.get(arm, 0)
            if flops_per_token:
                flops_points.append((estimated_flops, row["loss"]))
            rows_out.append({"arm": arm, "step": row["step"], "corpus_tokens": tokens,
                             "supervised_tokens": row["supervised"], "validation_loss": row["loss"],
                             "perplexity": __import__("math").exp(row["loss"]),
                             "pure_training_seconds": elapsed})
        val_tokens[arm] = points
        val_seconds[arm] = seconds
        val_flops[arm] = flops_points
        train_points = []
        for row in rows:
            if row["event"] != "update":
                continue
            if row["step"] % 10 == 0 or row["step"] == 1:
                train_points.append((row["total_tokens"]["corpus"], row["loss"]))
        train_tokens[arm] = train_points
    header = "arm,step,corpus_tokens,validation_supervised_tokens,validation_loss,perplexity,pure_training_seconds"
    if flops_per_token:
        header += ",estimated_training_flops_6N"
    (args.output / "metrics.csv").write_text(
        header + "\n"
        + "".join(f"{r['arm']},{r['step']},{r['corpus_tokens']},{r['supervised_tokens']},"
                  f"{r['validation_loss']:.10f},{r['perplexity']:.10f},{r['pure_training_seconds']:.6f}"
                  + (f",{r['corpus_tokens'] * flops_per_token[r['arm']]:.0f}" if flops_per_token else "")
                  + "\n"
                  for r in rows_out))
    svg(val_tokens, "consumed corpus tokens", "validation loss", args.output / "validation-loss-vs-tokens.svg")
    svg(val_seconds, "cumulative update seconds (excluding checkpoint/mirror waits)", "validation loss",
        args.output / "validation-loss-vs-time.svg")
    svg(train_tokens, "consumed corpus tokens", "training loss (every 10 steps)", args.output / "training-loss-vs-tokens.svg")
    if flops_per_token:
        svg(val_flops, "estimated training FLOPs (6N, excluding attention and CRA relation terms)", "validation loss",
            args.output / "validation-loss-vs-flops.svg")
    print(json.dumps({"arms": list(ARMS), "evaluations": len(rows_out), "output": str(args.output)}))


if __name__ == "__main__":
    main()
