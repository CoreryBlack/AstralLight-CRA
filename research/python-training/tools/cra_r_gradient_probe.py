#!/usr/bin/env python3
"""Per-module gradient norms for full vs answer/numeric supervision."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from cra_r_hv import data_gate
from cra_r_hv.train import build_model
from cra_training.model import Backend


def group(name: str) -> str:
    if name.startswith("embedding"):
        return "embedding"
    if name.startswith("output") or name == "final_norm":
        return "lm_head"
    if name.startswith("block."):
        parts = name.split(".")
        block = parts[1]
        rest = ".".join(parts[2:])
        if rest.startswith("attention.head."):
            head = rest.split(".")[2]
            tail = ".".join(rest.split(".")[3:])
            return f"block{block}.{tail}"
        if rest.startswith("ffn"):
            return f"block{block}.ffn"
        return f"block{block}.{rest.split('.')[0]}"
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--offsets", required=True, type=Path)
    parser.add_argument("--text", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    protocol = json.loads(args.protocol.read_text())
    data_gate.verify(root, args.data_gate.resolve(strict=True), args.data_gate_sha,
                     args.authorization.resolve(strict=True))
    texts = {json.loads(line)["id"]: json.loads(line)["text"] for line in args.text.open()}
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(protocol)
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.cuda().train()
    rows = [json.loads(line) for line in args.offsets.open()][:args.limit]
    report = {"format": "cra-r-gradient-objective-v1", "documents": len(rows), "targets": {}}
    for target in ("all", "answer", "numeric"):
        totals = {}
        count = 0
        for row in rows:
            text = texts[row["id"]]
            raw = text.encode()
            answer_start = raw.find(b"Answer:")
            tokens = torch.tensor([row["tokens"]], dtype=torch.int64, device="cuda")
            segments = torch.zeros_like(tokens)
            logits, _ = model(tokens, segments, backend=Backend("fp32"))
            log_probs = torch.log_softmax(logits[0, :-1].float(), dim=-1)
            targets = row["tokens"][1:]
            keep = []
            for index, token in enumerate(targets):
                start, end = row["offsets"][index + 1]
                piece = raw[start:end].decode("utf-8", "replace").strip()
                is_numeric = bool(re.fullmatch(r"[-+]?\d[\d,\.]*", piece))
                if target == "all":
                    ok = True
                elif target == "answer":
                    ok = start >= answer_start
                else:
                    ok = is_numeric
                keep.append(ok)
            mask = torch.tensor(keep, device="cuda")
            if not bool(mask.any()):
                continue
            loss = F.nll_loss(log_probs[mask], torch.tensor(targets, device="cuda")[mask])
            model.zero_grad(set_to_none=True)
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                key = group(name)
                totals[key] = totals.get(key, 0.0) + float(parameter.grad.norm()) ** 2
            count += 1
        report["targets"][target] = {key: value ** 0.5 / max(count, 1) for key, value in sorted(totals.items())}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"targets": {k: len(v) for k, v in report["targets"].items()}}))


if __name__ == "__main__":
    main()
