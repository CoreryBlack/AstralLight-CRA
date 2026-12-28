#!/usr/bin/env python3
"""Section- and token-class teacher-forced loss decomposition for CRA-R."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from cra_training.model import Backend

from cra_r_hv import data_gate
from cra_r_hv.train import build_model


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sections(text: str) -> dict[str, tuple[int, int]]:
    raw = text.encode()
    problem = raw.find(b"Problem:")
    solution = raw.find(b"Solution:")
    answer = raw.find(b"Answer:")
    if min(problem, solution, answer) < 0:
        raise SystemExit("missing section marker")
    return {"problem": (problem, solution), "solution": (solution, answer), "answer": (answer, len(raw))}


def classify(text: str, start: int, end: int, bounds) -> tuple[str, str]:
    if start < bounds["solution"][0]:
        section = "problem"
    elif start < bounds["answer"][0]:
        section = "solution"
    else:
        section = "answer"
    piece = text.encode()[start:end].decode("utf-8", "replace").strip()
    if not piece:
        return section, "format"
    if re.fullmatch(r"[-+]?\d[\d,\.]*", piece):
        return section, "numeric"
    if re.fullmatch(r"[+\-*/=^%<>|(){}\[\],\.:;]+", piece):
        return section, "symbolic"
    if re.fullmatch(r"[\s]+", piece):
        return section, "format"
    return section, "natural"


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
    model.cuda().eval()
    stats: dict[str, dict] = {}
    records = []
    with torch.no_grad():
        for line in args.offsets.open():
            row = json.loads(line)
            text = texts[row["id"]]
            bounds = sections(text)
            tokens = torch.tensor([row["tokens"]], dtype=torch.int64, device="cuda")
            segments = torch.zeros_like(tokens)
            logits, _ = model(tokens, segments, backend=Backend("fp32"))
            log_probs = torch.log_softmax(logits[0, :-1].float(), dim=-1)
            targets = row["tokens"][1:]
            losses = F.nll_loss(log_probs, torch.tensor(targets, device="cuda"), reduction="none")
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(-1)
            top1 = log_probs.argmax(-1).eq(torch.tensor(targets, device="cuda"))
            records.append({"id": row["id"], "tokens": len(targets)})
            for index, target in enumerate(targets):
                start, end = row["offsets"][index + 1]
                if target == 1:
                    section, subtype = "eos", "format"
                elif index + 1 >= len(row["offsets"]) or start == end:
                    section, subtype = "special", "format"
                else:
                    section, subtype = classify(text, start, end, bounds)
                for key in (f"section:{section}", f"type:{subtype}", f"both:{section}/{subtype}", "all"):
                    bucket = stats.setdefault(key, {"tokens": 0, "loss_sum": 0.0, "top1": 0, "entropy": 0.0, "rank_sum": 0.0})
                    bucket["tokens"] += 1
                    bucket["loss_sum"] += float(losses[index])
                    bucket["top1"] += int(top1[index])
                    bucket["entropy"] += float(entropy[index])
                    bucket["rank_sum"] += float((log_probs[index] > log_probs[index, target]).sum() + 1)
    for bucket in stats.values():
        count = bucket["tokens"]
        bucket["mean_loss"] = bucket["loss_sum"] / count
        bucket["perplexity"] = math.exp(bucket["mean_loss"])
        bucket["top1_accuracy"] = bucket["top1"] / count
        bucket["mean_entropy"] = bucket["entropy"] / count
        bucket["mean_rank"] = bucket["rank_sum"] / count
    result = {"format": "cra-r-token-loss-decomposition-v1", "documents": len(records),
              "beta": protocol["rescore_beta"], "classes": stats,
              "notes": ["teacher-forced losses on full training-format documents",
                        "section boundaries from byte markers", "no generation involved"]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"documents": len(records), "all_mean": stats["all"]["mean_loss"],
                      "answer_mean": stats["section:answer"]["mean_loss"],
                      "numeric_mean": stats["type:numeric"]["mean_loss"]}))


if __name__ == "__main__":
    main()
