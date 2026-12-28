"""Host preflight for CRA-R/0.1: hashes only, no optimizer step."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cra_training.data import PackedStream, Packing
from cra_training.formal_driver import environment

from . import data_gate
from .train import SCHEMA, build_model, initial_hash, source_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    data = data_gate.verify(root, args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    current = environment()
    environment_sha = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
    model = build_model({"seed": 20261202, "rescore_beta": args.beta})
    train_stream = PackedStream(data.documents(data_gate.TRAIN_SPLIT),
                                Packing(data.context, 8, data.vocab), 20261202)
    payload = {
        "schema": "cra-r-hv-preflight-v1",
        "protocol_schema": SCHEMA,
        "beta": args.beta,
        "source_sha256": source_sha256(),
        "environment_sha256": environment_sha,
        "environment": current,
        "initial_weights_sha256": initial_hash(model),
        "train_stream_sha256": train_stream.input_sha256.hex(),
        "gate_sha256": args.data_gate_sha,
        "authorization_sha256": data.authorization_sha256,
        "tokenizer_sha256": data.tokenizer_sha256,
        "train_documents": len(train_stream.documents),
        "train_corpus_tokens": sum(len(document) for document in train_stream.documents),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in
                      ("source_sha256", "environment_sha256", "initial_weights_sha256",
                       "train_stream_sha256")}))


if __name__ == "__main__":
    main()
