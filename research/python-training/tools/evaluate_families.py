#!/usr/bin/env python3
"""Per-family development loss for one frozen checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from array import array
from pathlib import Path

import torch
import torch.nn.functional as F

from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing
from cra_training.flashcra import make_model
from cra_training.formal_model import FORMAL_VARIANTS
from cra_training.model import Backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--data-gate", type=Path, required=True)
    parser.add_argument("--data-gate-sha256", required=True)
    parser.add_argument("--split-index", type=Path, required=True)
    parser.add_argument("--streams", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gate = json.loads(args.data_gate.read_text())
    if hashlib.sha256(args.data_gate.read_bytes()).hexdigest() != args.data_gate_sha256:
        raise SystemExit("data gate hash mismatch")
    index = json.loads(args.split_index.read_text())
    families = {row["id"]: row["family"] for row in index["rows"] if row["split"] == "validation"}
    streams = json.loads(args.streams.read_text())
    documents_by_family: dict[str, list[array]] = {}
    root = args.streams.parent
    for shard in streams["validation"]:
        path = root / shard["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != shard["sha256"]:
            raise SystemExit("validation shard hash mismatch")
        for line in path.read_text().splitlines():
            row = json.loads(line)
            documents_by_family.setdefault(families[row["id"]], []).append(array("H", row["tokens"]))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = make_model(config_for(args.arm, Profile.PARAM_MATCHED), args.arm, FORMAL_VARIANTS[args.arm])
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.cuda().eval()
    backend = Backend("fp32")
    report = {"arm": args.arm, "step": payload["progress"]["step"], "families": {}}
    with torch.no_grad(), backend.math_mode():
        for family, documents in sorted(documents_by_family.items()):
            stream = PackedStream(documents, Packing(1024, 8, 8192), 20261202)
            sums, supervised = [], 0
            while (rows := stream.next_batch()) is not None:
                tokens = torch.tensor([[t if t is not None else 0 for t, _ in row] for row in rows], dtype=torch.int64, device="cuda")
                segments = torch.tensor([[s if t is not None else -1 for t, s in row] for row in rows], dtype=torch.int64, device="cuda")
                labels = torch.full_like(tokens, -1)
                if tokens.shape[1] > 1:
                    same = (segments[:, 1:] == segments[:, :-1]) & (segments[:, 1:] >= 0)
                    labels[:, :-1] = torch.where(same, tokens[:, 1:], torch.full_like(tokens[:, 1:], -1))
                mask = labels >= 0
                logits, _ = model(tokens, segments, backend=backend)
                sums.append(float(F.cross_entropy(logits[mask], labels[mask], reduction="sum")))
                supervised += int(mask.sum())
            report["families"][family] = {"documents": len(documents), "supervised_tokens": supervised,
                                          "loss": math.fsum(sums) / supervised}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
