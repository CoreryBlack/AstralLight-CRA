#!/usr/bin/env python3
"""Teacher-forced sealed-bank loss for one frozen checkpoint (no decoding)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from array import array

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
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--bank-manifest", required=True)
    parser.add_argument("--bank-manifest-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = open(args.bank_manifest, "rb").read()
    if hashlib.sha256(manifest).hexdigest() != args.bank_manifest_sha256:
        raise SystemExit("sealed bank manifest hash mismatch; refusing to open")
    documents = []
    for line in open(args.tokens, "r", encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            documents.append(array("H", row["tokens"]))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = make_model(config_for(args.arm, Profile.PARAM_MATCHED), args.arm, FORMAL_VARIANTS[args.arm])
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.cuda().eval()
    stream = PackedStream(documents, Packing(1024, 8, 8192), 20261202)
    backend = Backend("fp32")
    sums, supervised = [], 0
    with torch.no_grad(), backend.math_mode():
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
    loss = math.fsum(sums) / supervised
    result = {"arm": args.arm, "step": payload["progress"]["step"], "status": "PASS",
              "sealed_bank_manifest_sha256": args.bank_manifest_sha256,
              "rows": len(documents), "supervised_tokens": supervised,
              "teacher_forced_loss": loss, "perplexity": math.exp(loss),
              "exact_match": "NOT_RUN", "decoder_protocol": "loss-only; no frozen greedy extractor"}
    with open(args.output, "w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
