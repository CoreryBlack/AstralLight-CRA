"""Greedy answer generation for the frozen CRA-R accuracy subset.

The decoder protocol is HV v2 `decoder.json`: greedy, lowest token id, at most
192 new tokens, stop at EOS or the first complete non-empty ``Answer:`` line.
No sampling, no prompt echo stripping, no auxiliary metadata in the input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from cra_training.config import Profile, config_for
from cra_training.flashcra import make_model
from cra_training.model import Backend

ANSWER_LINE = re.compile(r"(?:^|\n)Answer:[^\n]*\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--subset", required=True, type=Path)
    parser.add_argument("--subset-sha", required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tokenizer-sha")
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=192)
    parser.add_argument("--pool-mode", default="normal", choices=("normal","uniform","keep0","keep1","keep2","mask0","mask1","mask2"))
    parser.add_argument("--query-gamma", type=float, default=1.0)
    parser.add_argument("--slot-perturb", type=float, default=0.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if sha(args.subset) != args.subset_sha:
        raise SystemExit("accuracy subset hash mismatch")
    subset = json.loads(args.subset.read_text())
    tokenizer = None
    if args.tokenizer is not None:
        if sha(args.tokenizer) != args.tokenizer_sha:
            raise SystemExit("tokenizer hash mismatch")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if subset.get("status") != "FROZEN":
        raise SystemExit("accuracy subset is not frozen")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = make_model(config_for("C0", Profile.PARAM_MATCHED), "C0", "combined",
                       rescore_beta=args.beta)
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.cuda().eval()
    import cra_training.model as model_module
    if args.slot_perturb:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if ".slot." in name and name.endswith(".embedding"):
                    index = int(name.split(".slot.")[1].split(".")[0])
                    parameter.zero_()
                    parameter[index % parameter.numel()] = args.slot_perturb
    original_softmax = model_module.torch.softmax
    original_linear = model_module.Backend.head_linear_perhead
    gamma = args.query_gamma

    def patched_linear(self, weight, value, head_axis=-2):
        result = original_linear(self, weight, value, head_axis=head_axis)
        if gamma != 1.0 and weight.ndim == 3 and result.ndim == 5 and weight.shape[1] == 161:
            result = result.clone()
            result[..., :64] = result[..., :64] * gamma
        return result

    model_module.Backend.head_linear_perhead = patched_linear
    slots = config_for("C0", Profile.PARAM_MATCHED).slots
    pool_mode = args.pool_mode

    def patched_softmax(value, dim=None, *unused, **kwargs):
        if pool_mode != "normal" and value.ndim == 4 and value.shape[-1] == slots and value.shape[1] > slots:
            if pool_mode == "uniform":
                return torch.full_like(value, 1.0 / slots)
            kind, index = pool_mode[:4], int(pool_mode[-1])
            weights = torch.zeros_like(value)
            if kind == "keep":
                weights[..., index] = 1.0
            else:
                weights[...] = 1.0 / (slots - 1)
                weights[..., index] = 0.0
            return weights
        return original_softmax(value, dim=dim, **kwargs)

    model_module.torch.softmax = patched_softmax
    items = sorted(subset["items"], key=lambda item: len(item["prefix_ids"]))
    predictions = []
    with torch.no_grad():
        for start in range(0, len(items), args.batch):
            batch = items[start:start + args.batch]
            sequences = [list(item["prefix_ids"]) for item in batch]
            generated = [[] for _ in batch]
            stopped = [False] * len(batch)
            reason = [None] * len(batch)
            step = 0
            while step < args.max_new and not all(stopped):
                step += 1
                length = max(len(sequence) for sequence in sequences)
                tokens = torch.full((len(batch), length), 2, dtype=torch.int64, device="cuda")
                segments = torch.full((len(batch), length), -1, dtype=torch.int64, device="cuda")
                for row, sequence in enumerate(sequences):
                    tokens[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.int64, device="cuda")
                    segments[row, :len(sequence)] = 0
                logits, _ = model(tokens, segments, backend=Backend("fp32"))
                for row, sequence in enumerate(sequences):
                    if stopped[row]:
                        continue
                    token = int(torch.argmax(logits[row, len(sequence) - 1]).item())
                    sequence.append(token)
                    generated[row].append(token)
                    if token == 1:
                        stopped[row] = True
                        reason[row] = "eos"
                        continue
                    if tokenizer is not None:
                        text = tokenizer.decode(generated[row], skip_special_tokens=True)
                        if ANSWER_LINE.search(text):
                            stopped[row] = True
                            reason[row] = "answer-line"
            for row, item in enumerate(batch):
                text = None
                if tokenizer is not None:
                    text = tokenizer.decode(generated[row], skip_special_tokens=True)
                predictions.append({
                    "id": item["id"],
                    "output": text,
                    "generated_ids": generated[row],
                    "truncated": not stopped[row],
                    "stop_reason": reason[row] or "max-new-tokens",
                    "generated_tokens": len(generated[row]),
                })
    model_module.torch.softmax = original_softmax
    model_module.Backend.head_linear_perhead = original_linear
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions))
    print(json.dumps({"predictions": len(predictions), "truncated": sum(1 for row in predictions if row["truncated"])}))


if __name__ == "__main__":
    main()
