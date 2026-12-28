#!/usr/bin/env python3
"""Freeze the CRA-R/0.1 HV-COMPACT protocol from a host preflight receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from cra_r_hv import data_gate
from cra_r_hv.train import SCHEMA, source_sha256
from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--primary-root", required=True)
    parser.add_argument("--replica-root", required=True)
    parser.add_argument("--run-limit-seconds", type=int, default=None, help="optional hard guard; omit for no deadline")
    parser.add_argument("--publication-reserve-seconds", type=int, default=180)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--accumulation", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite a frozen protocol")
    root = Path(args.root).resolve(strict=True)
    data = data_gate.verify(root, args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    preflight = json.loads(args.preflight.read_text())
    if preflight.get("schema") != "cra-r-hv-preflight-v1":
        raise SystemExit("preflight schema mismatch")
    if preflight.get("beta") != args.beta:
        raise SystemExit("preflight beta mismatch")
    for key in ("source_sha256", "environment_sha256", "initial_weights_sha256",
                "train_stream_sha256", "gate_sha256", "authorization_sha256",
                "tokenizer_sha256"):
        value = preflight.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise SystemExit(f"preflight {key} is not a sha256")
    if preflight.get("source_sha256") != source_sha256():
        raise SystemExit("preflight source hash does not match the working tree")
    if preflight.get("gate_sha256") != args.data_gate_sha:
        raise SystemExit("preflight gate hash mismatch")
    if preflight.get("authorization_sha256") != data.authorization_sha256:
        raise SystemExit("preflight authorization hash mismatch")
    if preflight.get("tokenizer_sha256") != data.tokenizer_sha256:
        raise SystemExit("preflight tokenizer hash mismatch")
    packing = Packing(data.context, 8, data.vocab)
    train_docs = data.documents(data_gate.TRAIN_SPLIT)
    stream = PackedStream(train_docs, packing, 20261202)
    if preflight.get("train_stream_sha256") != stream.input_sha256.hex():
        raise SystemExit("preflight stream hash mismatch")
    batches = 0
    final_rows = 0
    while (rows := stream.next_batch()) is not None:
        batches += 1
        final_rows = len(rows)
    if batches % args.accumulation:
        raise SystemExit("packed batches are not divisible by the accumulation")
    steps = batches // args.accumulation
    allocated = 8 * 1024 * args.accumulation
    target = sum(len(document) for document in train_docs)
    milestones = [131072, 262144, 524288, 1048576, 2097152, target]
    if milestones != sorted(set(milestones)) or milestones[-1] != target:
        raise SystemExit("invalid milestone list")
    splits = {}
    for name in (data_gate.TRAIN_SPLIT, *data_gate.EVAL_SPLITS, *data_gate.RESEARCH_SPLITS):
        split = data.splits[name]
        splits[name] = {
            "documents": len(split.documents),
            "corpus_tokens": split.corpus_tokens,
            "manifest_sha256": split.manifest_sha256,
        }
    protocol = {
        "schema": SCHEMA,
        "status": "FROZEN",
        "run_id": "cra-r-hv-v1",
        "architecture": "CRA-R/0.1",
        "arm": "C0",
        "variant": "combined",
        "rescore_beta": args.beta,
        "model": config_for("C0", Profile.PARAM_MATCHED).to_json(),
        "parameters": 45219864,
        "seed": 20261202,
        "stream_seed": 20261202,
        "source_sha256": source_sha256(),
        "environment_sha256": preflight["environment_sha256"],
        "initial_weights_sha256": preflight["initial_weights_sha256"],
        "train_stream_sha256": preflight["train_stream_sha256"],
        "data": {
            "gate_sha256": args.data_gate_sha,
            "authorization_sha256": data.authorization_sha256,
            "tokenizer_sha256": data.tokenizer_sha256,
            "context": data.context,
            "vocab": data.vocab,
            "special": data.special,
            "splits": splits,
        },
        "batch": {
            "microbatch": 8,
            "accumulation": args.accumulation,
            "allocated_positions": allocated,
            "packed_batches": batches,
            "final_batch_rows": final_rows,
            "tail_policy": "the final update may consume the remaining complete packed batches when the stream ends with fewer than 8 rows; supervised-token normalization is unchanged, no padding rows are synthesized and no document is dropped",
        },
        "schedule": {
            "name": "cosine",
            "peak_lr": 3e-4,
            "min_lr": 3e-5,
            "warmup_steps": math.ceil(0.02 * steps),
            "total_steps": steps,
        },
        "milestones": milestones,
        "target_tokens": target,
        "evaluation": {
            "splits": list(data_gate.EVAL_SPLITS),
            "teacher_forced": True,
            "research_splits": list(data_gate.RESEARCH_SPLITS),
            "research_policy": "evaluated after training on the saved M0/M3/M6 checkpoints with the same frozen evaluator",
            "answer_accuracy": "FROZEN_SUBSET_POST_TRAINING",
        },
        "primary_root": args.primary_root,
        "replica_root": args.replica_root,
        "run_limit_seconds": args.run_limit_seconds,
        "publication_reserve_seconds": args.publication_reserve_seconds,
    }
    args.output.write_text(json.dumps(protocol, indent=2) + "\n")
    written = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(json.dumps({"protocol": str(args.output), "sha256": written,
                      "steps": steps, "target": target}))


if __name__ == "__main__":
    main()
