#!/usr/bin/env python3
"""CRA-R single-arm learning curves from its formal event log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def svg(points, xlabel, ylabel, path):
    width, height, pad = 720, 420, 56
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    if not xs:
        return
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1
    if ymax == ymin:
        ymax = ymin + 1

    def sx(value):
        return pad + (value - xmin) / (xmax - xmin) * (width - 2 * pad)

    def sy(value):
        return height - pad - (value - ymin) / (ymax - ymin) * (height - 2 * pad)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#333"/>',
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#333"/>',
             f'<text x="{width/2}" y="{height-14}" text-anchor="middle" font-size="13">{xlabel}</text>',
             f'<text x="14" y="{height/2}" transform="rotate(-90 14 {height/2})" text-anchor="middle" font-size="13">{ylabel}</text>']
    coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in points)
    parts.append(f'<polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{coords}"/>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.events.read_text().splitlines() if line.strip()]
    updates = [row for row in rows if row["event"] == "update"]
    validations = [row for row in rows if row["event"] == "validation"]
    cumulative = {}
    running = 0.0
    for row in updates:
        running += row["elapsed_seconds"]
        cumulative[row["step"]] = running
    csv = ["step,corpus_tokens,dev_iid,dev_ood_mean,research_subset_mean,pure_seconds,supervised"]
    points_iid, points_ood, points_time = [], [], []
    for row in validations:
        step = row["step"]
        splits = row["splits"]
        iid = splits["dev-iid"]["loss"]
        ood = [value["loss"] for name, value in splits.items() if name.startswith("dev-ood-")]
        corpus = next((item["total_tokens"]["corpus"] for item in updates if item["step"] == step), 0)
        seconds = cumulative.get(step, 0.0)
        supervised = splits["dev-iid"]["supervised"]
        csv.append(f"{step},{corpus},{iid:.10f},{sum(ood)/len(ood):.10f},,{seconds:.6f},{supervised}")
        points_iid.append((corpus, iid))
        points_ood.append((corpus, sum(ood) / len(ood)))
        points_time.append((seconds, iid))
    (args.output / "metrics.csv").write_text("\n".join(csv) + "\n")
    svg(points_iid, "consumed corpus tokens", "dev-IID validation loss", args.output / "dev-iid-vs-tokens.svg")
    svg(points_ood, "consumed corpus tokens", "mean of 8 Dev-OOD losses", args.output / "dev-ood-vs-tokens.svg")
    svg(points_time, "cumulative update seconds", "dev-IID validation loss", args.output / "dev-iid-vs-time.svg")
    train_points = [(row["total_tokens"]["corpus"], row["loss"]) for row in updates
                    if row["step"] % 10 == 0 or row["step"] == 1]
    svg(train_points, "consumed corpus tokens", "training loss (every 10 steps)", args.output / "train-loss-vs-tokens.svg")
    print(json.dumps({"validations": len(validations), "output": str(args.output)}))


if __name__ == "__main__":
    main()
