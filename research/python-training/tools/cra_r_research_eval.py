#!/usr/bin/env python3
"""Evaluate the Research strata on saved CRA-R checkpoints (post-training)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cra_r_hv import data_gate
from cra_r_hv.train import build_model
from cra_training.data import Packing
from cra_training.formal_driver import evaluate


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha", required=True)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--steps", required=True, help="comma-separated checkpoint steps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if sha(args.protocol) != args.protocol_sha:
        raise SystemExit("protocol hash mismatch")
    protocol = json.loads(args.protocol.read_text())
    root = Path(args.root).resolve(strict=True)
    data = data_gate.verify(root, args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    packing = Packing(data.context, protocol["batch"]["microbatch"], data.vocab)
    result = {"format": "cra-r-hv-research-eval-v1", "splits": {}, "checkpoints": {}}
    for step in (int(value) for value in args.steps.split(",")):
        checkpoint = args.checkpoint_root / f"step-{step:012d}" / "state.pt"
        model = build_model(protocol)
        import torch

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["training_state"]["model"], strict=True)
        model.cuda().eval()
        losses = {}
        for name in protocol["evaluation"]["research_splits"]:
            losses[name] = evaluate(model, data.documents(name), packing,
                                    protocol["stream_seed"], float("inf"))
        result["checkpoints"][str(step)] = losses
        del model
        torch.cuda.empty_cache()
        print(json.dumps({"step": step, "splits": len(losses)}), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
