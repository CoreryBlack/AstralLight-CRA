"""Decompose BF16 P2 ordered-pair drift with CPU controlled experiments.

Runs the same fixed weights/tokens through:
  - strict FP32
  - simulated BF16 (operand rounding, FP32 accumulation)
  - FP32 continuous path with only the selection scores quantized to BF16
  - ... to FP16
  - CPU autocast BF16 (native-like)
and compares shortlist membership/order, pair ledger, and k-boundary margins.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

import cra_training.model as model_module
from cra_training.config import ModelConfig
from cra_training.model import Backend, ThreeArmDecoder, causal_targets

DEVICE = torch.device("cpu")


def config() -> ModelConfig:
    return ModelConfig(
        width=64,
        heads=4,
        ffn=128,
        blocks=3,
        vocab=64,
        context=256,
        selected=(1, 2, 3),
        relation=16,
        slot_width=16,
        slots=3,
        shortlist=8,
        pair_cap=16,
        rounds=2,
    )


def quantize(scores: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return scores
    if mode == "bf16":
        return scores.to(torch.bfloat16).float()
    if mode == "fp16":
        return scores.to(torch.float16).float()
    if mode == "tf32":
        bits = scores.contiguous().view(torch.int32)
        return (bits & ~0x1FFF).view(torch.float32)
    raise ValueError(mode)


class Capture:
    def __init__(self, mode: str = "none", record_margin: bool = False):
        self.mode = mode
        self.record_margin = record_margin
        self.records: list[dict[str, Any]] = []
        self._original = None

    def _wrapper(self, scores, valid, k):
        original_scores = scores
        masked = scores.float().masked_fill(~valid, float("-inf"))
        record: dict[str, Any] = {}
        if self.record_margin:
            width = min(k + 1, masked.shape[-1])
            values = torch.topk(masked, width, dim=-1).values
            if width >= k + 1:
                margin = values[..., k - 1] - values[..., k]
            else:
                margin = torch.full_like(values[..., 0], float("inf"))
            quant_error = (
                original_scores.float() - quantize(original_scores.float(), "bf16")
            ).abs().amax(dim=-1)
            record = {
                "margin": margin.detach().cpu(),
                "quant_error": quant_error.detach().cpu(),
                "scale": values[..., k - 1].abs().detach().cpu(),
            }
        quantized = quantize(scores, self.mode) if self.mode != "none" else scores
        indices, rank_valid = self._original(quantized, valid, k)
        record["indices"] = indices.detach().cpu()
        record["rank_valid"] = rank_valid.detach().cpu()
        self.records.append(record)
        return indices, rank_valid

    def __enter__(self):
        self._original = model_module.stable_topk_desc
        model_module.stable_topk_desc = self._wrapper
        return self

    def __exit__(self, *_exc):
        model_module.stable_topk_desc = self._original
        return False


def build():
    cfg = config()
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=2026)
    tokens = torch.randint(0, cfg.vocab, (1, cfg.context), generator=torch.Generator().manual_seed(11))
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens, segments)
    return cfg, model, tokens, segments, labels


def run(
    model,
    tokens,
    segments,
    *,
    policy: str,
    quant_mode: str,
    autocast: bool,
    record_margin: bool,
):
    capture = Capture(quant_mode, record_margin=record_margin)
    backend = Backend(policy)
    context = (
        torch.autocast("cpu", dtype=torch.bfloat16)
        if autocast
        else torch.autocast("cpu", enabled=False)
    )
    with capture, torch.no_grad(), context:
        logits, ledger = model(
            tokens, segments, backend=backend, record_pairs=True
        )
    return logits.detach(), ledger, capture.records


def read_records(ledger, rows=256, heads=4):
    """Map ledger reads to (block,row,head,round,slot) for block/round stats."""

    sample = ledger[0]
    rounds, slots = 2, 3
    per_block = rows * heads * rounds * slots
    mapped = []
    for index, read in enumerate(sample):
        block = index // per_block
        remainder = index % per_block
        row = remainder // (heads * rounds * slots)
        remainder %= heads * rounds * slots
        head = remainder // (rounds * slots)
        remainder %= rounds * slots
        rr = remainder // slots
        slot = remainder % slots
        mapped.append((block + 1, row, head, rr, slot, read))
    return mapped


def compare_pairs(reference, variant, rows=256, heads=4):
    exact = 0
    same_set = 0
    different = 0
    mismatches = 0
    by_block: dict[int, list[int]] = {}
    by_round: dict[int, list[int]] = {}
    by_head: dict[int, list[int]] = {}
    by_slot: dict[int, list[int]] = {}
    ref_map = read_records(reference, rows, heads)
    var_map = read_records(variant, rows, heads)
    for ref, var in zip(ref_map, var_map):
        block, row, head, rr, slot, reads_ref = ref
        reads_var = var[5]
        a = [tuple(pair) for pair in reads_ref]
        b = [tuple(pair) for pair in reads_var]
        mismatches += a != b
        if a == b:
            exact += 1
        elif set(a) == set(b):
            same_set += 1
        else:
            different += 1
        for mapping, key in ((by_block, block), (by_round, rr), (by_head, head), (by_slot, slot)):
            entry = mapping.setdefault(key, [0, 0])
            entry[0] += a == b
            entry[1] += 1
    total = len(ref_map)
    return {
        "reads": total,
        "exact": exact,
        "same_set_different_order": same_set,
        "different_set": different,
        "exact_rate": exact / total,
        "same_set_rate": same_set / total,
        "different_set_rate": different / total,
        "by_block_exact_rate": {k: v[0] / v[1] for k, v in sorted(by_block.items())},
        "by_round_exact_rate": {k: v[0] / v[1] for k, v in sorted(by_round.items())},
        "by_head_exact_rate": {k: v[0] / v[1] for k, v in sorted(by_head.items())},
        "by_slot_exact_rate": {k: v[0] / v[1] for k, v in sorted(by_slot.items())},
    }


def compare_shortlists(reference_records, variant_records, calls_per_layer: int):
    total = 0
    exact = 0
    set_equal = 0
    top1_equal = 0
    by_layer: dict[int, list[int]] = {}
    for call, (ref, var) in enumerate(zip(reference_records, variant_records)):
        layer = call // calls_per_layer + 1
        a = ref["indices"]
        b = var["indices"]
        va = ref["rank_valid"]
        vb = var["rank_valid"]
        # Compare only valid ranks per group.
        exact_call = torch.equal(a, b) and torch.equal(va, vb)
        exact += int(exact_call)
        # set comparison per group over valid entries
        flat_a = a.reshape(-1, a.shape[-1])
        flat_b = b.reshape(-1, b.shape[-1])
        flat_va = va.reshape(-1, va.shape[-1])
        flat_vb = vb.reshape(-1, vb.shape[-1])
        set_equal_groups = 0
        top1_groups = 0
        order_equal_groups = 0
        for row in range(flat_a.shape[0]):
            seq_a = flat_a[row][flat_va[row]].tolist()
            seq_b = flat_b[row][flat_vb[row]].tolist()
            sa = set(seq_a)
            sb = set(seq_b)
            set_equal_groups += sa == sb
            order_equal_groups += seq_a == seq_b
            if sa and sb:
                top1_groups += flat_a[row][0].item() == flat_b[row][0].item()
        groups = flat_a.shape[0]
        by_layer.setdefault(layer, [0, 0, 0, 0, 0, 0])
        by_layer[layer][0] += exact_call
        by_layer[layer][1] += 1
        by_layer[layer][2] += set_equal_groups
        by_layer[layer][3] += top1_groups
        by_layer[layer][4] += groups
        by_layer[layer][5] += order_equal_groups
        total += 1
    return {
        "calls": total,
        "call_exact_rate": exact / max(total, 1),
        "by_layer": {
            layer: {
                "call_exact_rate": values[0] / values[1],
                "group_set_equal_rate": values[2] / max(values[4], 1),
                "group_order_equal_rate": values[5] / max(values[4], 1),
                "group_top1_equal_rate": values[3] / max(values[4], 1),
            }
            for layer, values in sorted(by_layer.items())
        },
    }


def margin_stats(records):
    margins = []
    rel_margins = []
    unstable = 0
    groups = 0
    for record in records:
        margin = record["margin"].reshape(-1)
        error = record["quant_error"].reshape(-1)
        scale = record["scale"].reshape(-1)
        keep = torch.isfinite(margin)
        margin = margin[keep]
        error = error[keep]
        scale = scale[keep]
        margins.append(margin)
        rel_margins.append(margin / scale.clamp_min(1e-12))
        unstable += int((margin <= 2.0 * error).sum())
        groups += margin.numel()
    all_margin = torch.cat(margins)
    all_relative = torch.cat(rel_margins)
    quantiles = torch.quantile(
        all_margin,
        torch.tensor([0.01, 0.05, 0.10, 0.25, 0.50, 0.90]),
    ).tolist()
    bf16_relative = 2.0**-8
    below = int((all_relative < bf16_relative).sum())
    return {
        "groups": groups,
        "margin_quantiles": dict(zip(["p01", "p05", "p10", "p25", "p50", "p90"], quantiles)),
        "relative_margin_quantiles": dict(
            zip(
                ["p01", "p05", "p10", "p25", "p50", "p90"],
                torch.quantile(
                    all_relative,
                    torch.tensor([0.01, 0.05, 0.10, 0.25, 0.50, 0.90]),
                ).tolist(),
            )
        ),
        "fraction_relative_margin_below_bf16_ulp": below / max(groups, 1),
        "predicted_boundary_unstable_fraction": unstable / max(groups, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, model, tokens, segments, labels = build()
    calls_per_layer = cfg.rounds * (cfg.context // 256) * 2
    fp32 = run(
        model,
        tokens,
        segments,
        policy="fp32",
        quant_mode="none",
        autocast=False,
        record_margin=True,
    )
    variants = {
        "simulated_bf16": run(
            model,
            tokens,
            segments,
            policy="bf16_simulated",
            quant_mode="none",
            autocast=False,
            record_margin=False,
        ),
        "fp32_quant_bf16_scores": run(
            model,
            tokens,
            segments,
            policy="fp32",
            quant_mode="bf16",
            autocast=False,
            record_margin=False,
        ),
        "fp32_quant_fp16_scores": run(
            model,
            tokens,
            segments,
            policy="fp32",
            quant_mode="fp16",
            autocast=False,
            record_margin=False,
        ),
        "fp32_quant_tf32_scores": run(
            model,
            tokens,
            segments,
            policy="fp32",
            quant_mode="tf32",
            autocast=False,
            record_margin=False,
        ),
        "cpu_autocast_bf16": run(
            model,
            tokens,
            segments,
            policy="fp32",
            quant_mode="none",
            autocast=True,
            record_margin=False,
        ),
    }
    report: dict[str, Any] = {
        "device": "cpu",
        "config": cfg.to_json(),
        "context": cfg.context,
        "note": "CPU controlled proxy; native A100 per-layer rerun is blocked by SSH credential failure.",
        "fp32_margin": margin_stats(fp32[2]),
        "variants": {},
    }
    for name, variant in variants.items():
        report["variants"][name] = {
            "pairs_vs_fp32": compare_pairs(fp32[1], variant[1]),
            "shortlists_vs_fp32": compare_shortlists(
                fp32[2], variant[2], calls_per_layer
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
