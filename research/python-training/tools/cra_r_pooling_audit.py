#!/usr/bin/env python3
"""Pooling audit: forward usage, softmax axis, weight statistics, gradients, interventions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from cra_r_hv import data_gate
from cra_r_hv.train import build_model
from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing, batch_tensors
from cra_training.model import Backend, causal_targets_packed
import cra_training.model as model_module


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
    model = build_model(protocol)
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.cuda().eval()
    config = config_for("C0", Profile.PARAM_MATCHED)
    slots = config.slots
    stream = PackedStream(data.documents("dev-iid"), Packing(1024, 8, 8192), protocol["stream_seed"])
    rows = stream.next_batch()
    tokens, segments = batch_tensors(rows)
    labels = causal_targets_packed(tokens, segments)
    mask = labels >= 0
    tokens, segments, labels, mask = (value.cuda() for value in (tokens, segments, labels, mask))

    original_softmax = model_module.torch.softmax
    original_sum = torch.sum
    captured = []
    weighted_reads = []
    mode = ["normal"]

    def patched_softmax(value, dim=None, *unused, **kwargs):
        if value.ndim == 4 and value.shape[-1] == slots and value.shape[1] > slots:
            captured.append((value.detach(), dim))
            if mode[0] == "normal":
                return original_softmax(value, dim=dim, **kwargs)
            if mode[0] == "uniform":
                return torch.full_like(value, 1.0 / slots)
            kind, index = mode[0].split(":")
            index = int(index)
            weights = torch.zeros_like(value)
            if kind == "keep":
                weights[..., index] = 1.0
            else:  # mask
                weights[...] = 1.0 / (slots - 1)
                weights[..., index] = 0.0
            return weights
        return original_softmax(value, dim=dim, **kwargs)

    def patched_sum(value, dim=None, *unused, **kwargs):
        if torch.is_tensor(value) and value.ndim == 5 and dim == -2 and value.shape[-2] == slots:
            weighted_reads.append(value.detach())
        return original_sum(value, dim=dim, **kwargs) if dim is not None else original_sum(value, **kwargs)

    model_module.torch.softmax = patched_softmax
    torch.sum = patched_sum
    try:
        with torch.no_grad(), Backend("fp32").math_mode():
            logits, _ = model(tokens, segments, backend=Backend("fp32"))
        stats = []
        for value, dim in captured:
            probabilities = original_softmax(value, dim=dim)
            stats.append({
                "shape": list(value.shape),
                "softmax_dim": dim,
                "axis_is_last": dim in (-1, value.ndim - 1),
                "logit_std": float(value.std()),
                "logit_range": float((value.max() - value.min())),
                "weight_mean": [float(x) for x in probabilities.mean(dim=(0, 1, 2))],
                "weight_std_across_slots": float(probabilities.std(dim=-1).mean()),
                "max_abs_deviation_from_uniform": float((probabilities - 1.0 / slots).abs().max()),
                "effective_slots": float(torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)).mean()),
            })
        read_stats = []
        if len(captured) == len(weighted_reads):
            for (value, dim), weighted in zip(captured, weighted_reads):
                weights = original_softmax(value, dim=dim)
                reads = weighted / weights[..., None].clamp_min(1e-12)
                normalized = reads / reads.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                similarity = normalized @ normalized.transpose(-1, -2)
                count = similarity.shape[-1]
                mask_slots = torch.ones(count, count, dtype=torch.bool, device=similarity.device)
                mask_slots.fill_diagonal_(False)
                read_stats.append({
                    "shape": list(reads.shape),
                    "slot_pairwise_cosine_distance": float((1.0 - similarity[..., mask_slots]).mean()),
                    "slot_read_norm": [float(x) for x in reads.norm(dim=-1).mean(dim=(0, 1, 2))],
                    "max_abs_slot_read_diff": float((reads.max(dim=-2).values - reads.min(dim=-2).values).abs().max()),
                })
        base_loss = None
        conditions = {}
        for condition in ("normal", "uniform", "keep:0", "keep:1", "keep:2", "mask:0", "mask:1", "mask:2"):
            mode[0] = condition
            captured.clear()
            with torch.no_grad(), Backend("fp32").math_mode():
                output, _ = model(tokens, segments, backend=Backend("fp32"))
                loss = torch.nn.functional.cross_entropy(output[mask], labels[mask])
            conditions[condition] = float(loss)
            if condition == "normal":
                base_loss = float(loss)
        model_module.torch.softmax = original_softmax
        torch.sum = original_sum
        mode[0] = "normal"
        captured.clear()
        model.train()
        model.zero_grad(set_to_none=True)
        with Backend("fp32").math_mode():
            output, _ = model(tokens, segments, backend=Backend("fp32"))
            loss = torch.nn.functional.cross_entropy(output[mask], labels[mask])
            loss.backward()
        names = dict(model.named_parameters())
        gradients = {}
        for key in ("block.4.attention.head.0.pool_input", "block.4.attention.head.0.pool_state",
                    "block.4.attention.head.0.pair_query", "block.4.attention.head.0.pair_value",
                    "block.4.attention.head.0.write_gate", "block.4.attention.head.0.write_delta"):
            parameter = names[key]
            gradients[key] = {"norm": None if parameter.grad is None else float(parameter.grad.norm()),
                              "parameter_norm": float(parameter.norm())}
        report = {"format": "cra-r-pooling-audit-v1", "checkpoint": int(payload["progress"]["step"]),
                  "slots": slots, "tokens": int(mask.sum()), "softmax_calls": len(stats),
                  "pool_statistics": stats, "read_statistics": read_stats, "conditions": conditions,
                  "delta_vs_normal": {k: v - base_loss for k, v in conditions.items()},
                  "gradients": gradients,
                  "participation": {
                      "pool_input_in_forward": "concatenated into x_proj_weight and used for pool_query",
                      "pool_state_in_forward": "projected state used for pool_logits",
                      "softmax_axis": "last dimension = slots",
                      "gradients_present": all(v["norm"] is not None and v["norm"] > 0 for v in gradients.values()),
                  }}
    finally:
        model_module.torch.softmax = original_softmax
        torch.sum = original_sum
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checkpoint": report["checkpoint"], "conditions": conditions,
                      "pool_grads": {k: gradients[k]["norm"] for k in gradients}}))


if __name__ == "__main__":
    main()
