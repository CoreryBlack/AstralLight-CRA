#!/usr/bin/env python3
"""Trace where slot differences vanish: state -> query -> scores -> read -> pooling."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import cra_training.model as model_module
from cra_r_hv import data_gate
from cra_r_hv.train import build_model
from cra_training.data import PackedStream, Packing
from cra_training.model import Backend


def pairwise_cos(tensor: torch.Tensor) -> float:
    # tensor [..., slots, d]
    normalized = tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    similarity = normalized @ normalized.transpose(-1, -2)
    count = similarity.shape[-1]
    mask = torch.ones(count, count, dtype=torch.bool, device=similarity.device)
    mask.fill_diagonal_(False)
    return float((1.0 - similarity[..., mask]).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--slot-perturb", type=float, default=0.0)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    protocol = json.loads(args.protocol.read_text())
    data = data_gate.verify(root, args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(protocol)
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    if args.slot_perturb:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if ".slot." in name and name.endswith(".embedding"):
                    index = int(name.split(".slot.")[1].split(".")[0])
                    parameter.zero_()
                    parameter[index % parameter.numel()] = args.slot_perturb
    model.cuda().eval()
    documents = data.documents("dev-iid")[:1]
    stream = PackedStream(documents, Packing(512, 1, 8192), protocol["stream_seed"])
    rows = stream.next_batch()
    tokens = torch.tensor([[token if token is not None else 0 for token, _ in row] for row in rows],
                          dtype=torch.int64, device="cuda")
    segments = torch.tensor([[segment if token is not None else -1 for token, segment in row]
                             for row in rows], dtype=torch.int64, device="cuda")

    state_records = []
    query_records = []
    traces = []
    ledgers = []
    valid_holder = [None]
    original_linear = model_module.Backend.head_linear_perhead
    original_rope = model_module.rope
    original_attention = model_module.cra_attention

    def linear(self, weight, value, head_axis=-2):
        result = original_linear(self, weight, value, head_axis=head_axis)
        if weight.ndim == 3 and result.ndim == 5 and weight.shape[1] == 161:
            state_records.append({"input_state": value.detach(), "state_proj": result.detach()})
        return result

    def rope(vector, ordinal, base=10000.0):
        if vector.ndim == 5:
            query_records.append(vector.detach())
        return original_rope(vector, ordinal, base)

    def attention(module, x, layout, backend, config, **kwargs):
        kwargs["record_trace"] = True
        if valid_holder[0] is None:
            valid_holder[0] = layout.valid
        result = original_attention(module, x, layout, backend, config, **kwargs)
        traces.append(result[2])
        if result[1] is not None:
            ledgers.append(result[1])
        return result

    model_module.Backend.head_linear_perhead = linear
    model_module.rope = rope
    model_module.cra_attention = attention
    try:
        with torch.no_grad(), Backend("fp32").math_mode():
            model(tokens, segments, backend=Backend("fp32"), record_pairs=True)
    finally:
        model_module.Backend.head_linear_perhead = original_linear
        model_module.rope = original_rope
        model_module.cra_attention = original_attention

    blocks = []
    for block_index, trace in enumerate(traces):
        rounds = []
        for round_index, round_trace in enumerate(trace["rounds"]):
            call = block_index * len(trace["rounds"]) + round_index
            valid = valid_holder[0]
            state = round_trace["state_after"][valid]
            position = round_trace["position_weights"][valid]
            pair = round_trace["pair_weights"][valid]
            mix = round_trace["mix_gate"][valid]
            read = round_trace["read"][valid]
            record = {}
            if call < len(state_records) and call < len(query_records):
                state_proj = state_records[call]["state_proj"][valid_holder[0]]
                state_query = state_proj[..., :64]
                rope_input = query_records[call][valid_holder[0]]
                base = rope_input - state_query
                record.update({
                    "state_query_norm_mean": float(state_query.norm(dim=-1).mean()),
                    "base_query_norm_mean": float(base.norm(dim=-1).mean()),
                    "state_query_ratio": float(state_query.norm(dim=-1).mean() / base.norm(dim=-1).mean().clamp_min(1e-12)),
                    "state_query_slot_cosine_distance": pairwise_cos(state_query),
                    "query_slot_cosine_distance": pairwise_cos(rope_input),
                })
            record.update({
                "state_slot_cosine_distance": pairwise_cos(state),
                "position_slot_cosine_distance": pairwise_cos(position),
                "pair_slot_cosine_distance": pairwise_cos(pair),
                "mix_gate_slot_std": float(mix.std(dim=-1).mean()),
                "read_slot_cosine_distance": pairwise_cos(read),
                "position_top1_overlap": float((position.argmax(-1).unsqueeze(-1) == position.argmax(-1).unsqueeze(-2)).float().mean()),
                "read_norm": float(read.norm(dim=-1).mean()),
            })
            rounds.append(record)
        blocks.append({"block": block_index, "rounds": rounds})
    report = {"format": "cra-r-slot-collapse-trace-v1", "checkpoint": int(payload["progress"]["step"]),
              "blocks": blocks,
              "notes": ["one Dev-IID document, 512 tokens", "state_query = first 64 dims of state_proj",
                        "base_query inferred as rope_input - state_query"]}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checkpoint": report["checkpoint"], "blocks": len(blocks)}))


if __name__ == "__main__":
    main()
