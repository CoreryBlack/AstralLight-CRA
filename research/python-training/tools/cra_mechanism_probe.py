#!/usr/bin/env python3
"""Low-overhead CRA mechanism probe on a frozen checkpoint.

Runs two development documents through the exact frozen CRA path with
record_pairs and an instrumented record_trace wrapper, then reports ordered
pair, mix-gate, slot-state and round-update statistics. It never trains and
does not alter any checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import cra_training.model as model_module
from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing
from cra_training.flashcra import make_model
from cra_training.formal_data_gate import verify_handoff
from cra_training.formal_model import FORMAL_VARIANTS
from cra_training.model import Backend


def entropy(weights: torch.Tensor) -> float:
    probabilities = weights.flatten()
    probabilities = probabilities[probabilities > 0]
    if probabilities.numel() == 0:
        return 0.0
    return float(-(probabilities * probabilities.log()).sum() / math.log(max(2, probabilities.numel())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--data-gate", type=Path, required=True)
    parser.add_argument("--data-gate-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data = verify_handoff(args.data_gate, args.data_gate_sha256, vocab=8192, context=1024)
    documents = data.documents("validation")[:2]
    stream = PackedStream(documents, Packing(256, 2, 8192), 20261202)
    rows = stream.next_batch()
    tokens = torch.tensor([[token if token is not None else 0 for token, _ in row] for row in rows],
                          dtype=torch.int64, device=args.device)
    segments = torch.tensor([[segment if token is not None else -1 for token, segment in row] for row in rows],
                            dtype=torch.int64, device=args.device)
    if args.device == "cpu":
        from cra_training.model import ThreeArmDecoder
        model = ThreeArmDecoder(config_for(args.arm, Profile.PARAM_MATCHED), args.arm)
    else:
        model = make_model(config_for(args.arm, Profile.PARAM_MATCHED), args.arm, FORMAL_VARIANTS[args.arm])
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.to(args.device).eval()
    traces = []
    ledgers_by_block = []
    layout_valid = [None]
    original = model_module.cra_attention
    original_run = model_module._Block.run

    def wrapped(module, x, layout, backend, config, **kwargs):
        kwargs["record_trace"] = True
        result = original(module, x, layout, backend, config, **kwargs)
        traces.append(result[2])
        return result

    def run_wrapped(block, states, layout, backend, config, **kwargs):
        if layout_valid[0] is None:
            layout_valid[0] = layout.valid
        result = original_run(block, states, layout, backend, config, **kwargs)
        if block.cra:
            ledgers_by_block.append(result[1])
        return result

    model_module.cra_attention = wrapped
    model_module._Block.run = run_wrapped
    try:
        with torch.no_grad():
            _logits, _ledgers = model(tokens, segments, backend=Backend("fp32"), record_pairs=True)
    finally:
        model_module.cra_attention = original
        model_module._Block.run = original_run
    blocks = []
    for block_number, trace in zip(config_for(args.arm, Profile.PARAM_MATCHED).selected, traces):
        rounds = []
        previous_state = None
        for round_index, round_trace in enumerate(trace["rounds"]):
            valid = layout_valid[0]
            state_full = round_trace["state_after"]
            state = state_full[valid]
            if previous_state is None:
                update = None
            else:
                update = (state - previous_state).norm() / previous_state.norm().clamp_min(1e-12)
            slot_states = state.reshape(state.shape[0], state.shape[1], state.shape[2], state.shape[3], -1)
            normalized = slot_states / slot_states.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            similarity = normalized @ normalized.transpose(-1, -2)
            count = similarity.shape[-1]
            mask = torch.ones(count, count, dtype=torch.bool, device=similarity.device)
            mask.fill_diagonal_(False)
            slot_distance = float((1.0 - similarity[..., mask]).mean())
            mix = round_trace["mix_gate"]
            rounds.append({
                "round": round_index,
                "mix_gate_mean": float(mix.mean()),
                "mix_gate_std": float(mix.std()),
                "mix_gate_saturated_high": float((mix > 0.99).float().mean()),
                "mix_gate_saturated_low": float((mix < 0.01).float().mean()),
                "state_norm": float(state.norm()),
                "valid_positions": int(valid.sum()),
                "update_relative_norm": None if update is None else float(update),
                "slot_pairwise_cosine_distance": slot_distance,
                "read_norm": float(round_trace["read"].norm()),
                "position_entropy": entropy(round_trace["position_weights"]),
            })
            previous_state = state
        blocks.append({"block": block_number, "rounds": rounds})
    pair_stats = []
    round_sets = []
    for block_index, block_ledger in enumerate(ledgers_by_block):
        block_sets = []
        for round_index, pairs in enumerate(block_ledger):
            valid = (pairs[..., 0] >= 0) & (pairs[..., 1] >= 0) & layout_valid[0][..., None, None, None]
            valid = pairs[valid]
            pairs_set = {tuple(pair) for pair in valid.reshape(-1, 2).tolist()}
            block_sets.append(pairs_set)
            pair_stats.append({"block_index": block_index, "round": round_index,
                               "valid_pairs": int(valid.numel() // 2),
                               "unique_pairs": len(pairs_set),
                               "self_pairs": sum(1 for left, right in pairs_set if left == right)})
        if len(block_sets) >= 2:
            overlap = len(block_sets[0] & block_sets[1]) / max(1, len(block_sets[0] | block_sets[1]))
            pair_stats.append({"block_index": block_index, "round": "overlap_0_1", "jaccard": overlap})
        round_sets.append(block_sets)
    result = {"arm": args.arm, "step": payload["progress"]["step"], "documents": len(documents),
              "blocks": blocks, "pair_stats": pair_stats,
              "limitations": ["two development documents only", "CPU diagnostic forward, not training",
                              "slot distance is a representation statistic, not a causal mechanism claim"]}
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
