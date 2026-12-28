#!/usr/bin/env python3
"""CRA-R mechanism probe on a frozen HV checkpoint (CPU, two documents)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import cra_training.model as model_module
from cra_r_hv import data_gate
from cra_r_hv.train import attach_beta
from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing
from cra_training.model import Backend, ThreeArmDecoder


def entropy(weights: torch.Tensor) -> float:
    values = weights.flatten()
    values = values[values > 0]
    if values.numel() == 0:
        return 0.0
    return float(-(values * values.log()).sum() / math.log(max(2, values.numel())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    protocol = json.loads(args.protocol.read_text())
    data = data_gate.verify(root, args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ThreeArmDecoder(config_for("C0", Profile.PARAM_MATCHED), "C0",
                            rescore_beta=protocol["rescore_beta"])
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.eval()
    documents = data.documents("dev-iid")[:2]
    stream = PackedStream(documents, Packing(256, 2, 8192), protocol["stream_seed"])
    rows = stream.next_batch()
    tokens = torch.tensor([[token if token is not None else 0 for token, _ in row] for row in rows], dtype=torch.int64)
    segments = torch.tensor([[segment if token is not None else -1 for token, segment in row] for row in rows], dtype=torch.int64)
    traces, ledgers = [], []
    original = model_module.cra_attention
    original_run = model_module._Block.run
    valid_holder = [None]

    def wrapped(module, x, layout, backend, config, **kwargs):
        kwargs["record_trace"] = True
        result = original(module, x, layout, backend, config, **kwargs)
        traces.append(result[2])
        return result

    def run_wrapped(block, states, layout, backend, config, **kwargs):
        if valid_holder[0] is None:
            valid_holder[0] = layout.valid
        result = original_run(block, states, layout, backend, config, **kwargs)
        if block.cra:
            ledgers.append(result[1])
        return result

    model_module.cra_attention = wrapped
    model_module._Block.run = run_wrapped
    try:
        with torch.no_grad():
            model(tokens, segments, backend=Backend("fp32"), record_pairs=True)
    finally:
        model_module.cra_attention = original
        model_module._Block.run = original_run
    config = config_for("C0", Profile.PARAM_MATCHED)
    blocks = []
    for block_number, trace in zip(config.selected, traces):
        rounds = []
        previous = None
        for index, round_trace in enumerate(trace["rounds"]):
            valid = valid_holder[0]
            state = round_trace["state_after"][valid]
            update = None if previous is None else float(
                (state - previous).norm() / previous.norm().clamp_min(1e-12))
            slot_states = state.reshape(state.shape[0], state.shape[1], state.shape[2], state.shape[3], -1)
            normalized = slot_states / slot_states.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            similarity = normalized @ normalized.transpose(-1, -2)
            count = similarity.shape[-1]
            mask = torch.ones(count, count, dtype=torch.bool)
            mask.fill_diagonal_(False)
            rounds.append({
                "round": index,
                "mix_gate_mean": float(round_trace["mix_gate"].mean()),
                "mix_gate_std": float(round_trace["mix_gate"].std()),
                "mix_gate_saturated_high": float((round_trace["mix_gate"] > 0.99).float().mean()),
                "mix_gate_saturated_low": float((round_trace["mix_gate"] < 0.01).float().mean()),
                "state_norm": float(state.norm()),
                "update_relative_norm": update,
                "slot_pairwise_cosine_distance": float((1.0 - similarity[..., mask]).mean()),
                "read_norm": float(round_trace["read"].norm()),
            })
            previous = state
        blocks.append({"block": block_number, "rounds": rounds})
    pair_stats = []
    for block_index, ledger in enumerate(ledgers):
        sets = []
        for round_index, pairs in enumerate(ledger):
            valid = (pairs[..., 0] >= 0) & (pairs[..., 1] >= 0) & valid_holder[0][..., None, None, None]
            chosen = pairs[valid].reshape(-1, 2)
            pair_set = {tuple(pair) for pair in chosen.tolist()}
            sets.append(pair_set)
            pair_stats.append({"block_index": block_index, "round": round_index,
                               "valid_pairs": len(chosen), "unique_pairs": len(pair_set),
                               "self_pairs": sum(1 for left, right in pair_set if left == right)})
        if len(sets) >= 2:
            pair_stats.append({"block_index": block_index, "round": "overlap_0_1",
                               "jaccard": len(sets[0] & sets[1]) / max(1, len(sets[0] | sets[1]))})
    result = {
        "format": "cra-r-hv-mechanism-probe-v1",
        "step": payload["progress"]["step"],
        "beta": protocol["rescore_beta"],
        "documents": len(documents),
        "blocks": blocks,
        "pair_stats": pair_stats,
        "limitations": ["two dev-iid documents only", "CPU diagnostic forward, not training",
                        "observational summaries, not causal mechanism claims"],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"step": result["step"], "blocks": len(blocks), "pairs": len(pair_stats)}))


if __name__ == "__main__":
    main()
