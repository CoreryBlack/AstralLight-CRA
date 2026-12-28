#!/usr/bin/env python3
"""Per-item sealed-bank NLL and paired comparison statistics for frozen arms.

Recomputes each bank item in isolation under the frozen tokenizer stream,
then reports pairwise win/loss counts, mean delta and a bootstrap interval.
This decomposes the same teacher-forced metric; it does not decode answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from array import array
from pathlib import Path

import torch
import torch.nn.functional as F

from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing
from cra_training.flashcra import make_model
from cra_training.formal_model import FORMAL_VARIANTS
from cra_training.model import Backend

ARMS = ("T0", "L0", "C0")


def item_losses(model, documents, backend):
    losses = []
    with torch.no_grad(), backend.math_mode():
        for document in documents:
            stream = PackedStream([document], Packing(1024, 1, 8192), 20261202)
            total, supervised = [], 0
            while (rows := stream.next_batch()) is not None:
                tokens = torch.tensor([[t if t is not None else 0 for t, _ in row] for row in rows],
                                      dtype=torch.int64, device="cuda")
                segments = torch.tensor([[s if t is not None else -1 for t, s in row] for row in rows],
                                        dtype=torch.int64, device="cuda")
                labels = torch.full_like(tokens, -1)
                if tokens.shape[1] > 1:
                    same = (segments[:, 1:] == segments[:, :-1]) & (segments[:, 1:] >= 0)
                    labels[:, :-1] = torch.where(same, tokens[:, 1:], torch.full_like(tokens[:, 1:], -1))
                mask = labels >= 0
                if not bool(mask.any()):
                    continue
                logits, _ = model(tokens, segments, backend=backend)
                total.append(float(F.cross_entropy(logits[mask], labels[mask], reduction="sum")))
                supervised += int(mask.sum())
            if supervised == 0:
                raise SystemExit("bank item produced no supervised tokens")
            losses.append({"loss": math.fsum(total) / supervised, "supervised": supervised})
    return losses


def bootstrap(deltas, seed=20261202, draws=10000):
    generator = random.Random(seed)
    means = []
    count = len(deltas)
    for _ in range(draws):
        means.append(sum(deltas[generator.randrange(count)] for _ in range(count)) / count)
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True,
                        help="directory holding <arm>/step-000000000513/state.pt")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--bank-manifest", type=Path, required=True)
    parser.add_argument("--bank-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.bank_manifest.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != args.bank_manifest_sha256:
        raise SystemExit("sealed bank manifest hash mismatch; refusing to open")
    ids, documents = [], []
    for line in args.tokens.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            ids.append(row["id"])
            documents.append(array("H", row["tokens"]))
    per_arm = {}
    for arm in ARMS:
        payload = torch.load(args.checkpoint_root / arm / "step-000000000513" / "state.pt",
                             map_location="cpu", weights_only=True)
        model = make_model(config_for(arm, Profile.PARAM_MATCHED), arm, FORMAL_VARIANTS[arm])
        model.load_state_dict(payload["training_state"]["model"], strict=True)
        model.cuda().eval()
        per_arm[arm] = item_losses(model, documents, Backend("fp32"))
        del model
        torch.cuda.empty_cache()
        total = sum(row["loss"] * row["supervised"] for row in per_arm[arm])
        supervised = sum(row["supervised"] for row in per_arm[arm])
        print(json.dumps({"arm": arm, "items": len(per_arm[arm]), "supervised": supervised,
                          "reconstructed_loss": total / supervised}))
    pairs = {}
    for left, right in (("C0", "T0"), ("C0", "L0"), ("L0", "T0")):
        deltas = [a["loss"] - b["loss"] for a, b in zip(per_arm[left], per_arm[right])]
        low, high = bootstrap(deltas)
        pairs[f"{left}-minus-{right}"] = {
            "mean_delta": sum(deltas) / len(deltas),
            "median_delta": sorted(deltas)[len(deltas) // 2],
            "bootstrap_95_interval": [low, high],
            "items_favoring_left": sum(1 for d in deltas if d < 0),
            "items_favoring_right": sum(1 for d in deltas if d > 0),
            "items_tied": sum(1 for d in deltas if d == 0),
            "note": "negative delta favors the left arm; item-level teacher-forced NLL, not answer accuracy",
        }
    result = {
        "format": "cra-blind-paired-stats-v1",
        "status": "PASS",
        "sealed_bank_manifest_sha256": args.bank_manifest_sha256,
        "items": len(ids),
        "per_arm": {arm: {"teacher_forced_loss": sum(r["loss"] * r["supervised"] for r in rows)
                          / sum(r["supervised"] for r in rows),
                          "supervised_tokens": sum(r["supervised"] for r in rows)}
                    for arm, rows in per_arm.items()},
        "pairs": pairs,
        "limitations": ["per-item decomposition computed after the bank was opened",
                        "single seed; no p-value claim",
                        "teacher-forced loss is not answer accuracy"],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
