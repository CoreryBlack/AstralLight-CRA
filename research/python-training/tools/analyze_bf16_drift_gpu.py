"""GPU decomposition of native-BF16 P2 ordered-pair drift."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder
from analyze_bf16_drift_cpu import (
    Capture,
    compare_pairs,
    compare_shortlists,
    margin_stats,
)

DEVICE = torch.device("cuda")


class null:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False


def build(length: int):
    cfg = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=2026)
    model = model.to(DEVICE)
    tokens = torch.randint(
        0, cfg.vocab, (1, length), generator=torch.Generator().manual_seed(11 + length)
    ).to(DEVICE)
    segments = torch.zeros_like(tokens)
    return cfg, model, tokens, segments


def run(model, tokens, segments, *, policy, quant, autocast):
    capture = Capture(quant, record_margin=(quant == "none" and policy == "fp32" and not autocast))
    backend = Backend(policy)
    context = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else null()
    with capture, torch.no_grad(), context:
        _, ledger = model(tokens, segments, backend=backend, record_pairs=True)
    return ledger, capture.records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, model, tokens, segments = build(1024)
    reference_ledger, reference_records = run(
        model, tokens, segments, policy="fp32", quant="none", autocast=False
    )
    calls_per_layer = cfg.rounds * (1024 // 256) * 2
    variants = {
        "native_bf16": dict(policy="fp32", quant="none", autocast=True),
        "score_quant_bf16": dict(policy="fp32", quant="bf16", autocast=False),
        "score_quant_fp16": dict(policy="fp32", quant="fp16", autocast=False),
        "simulated_bf16": dict(policy="bf16_simulated", quant="none", autocast=False),
    }
    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "config": cfg.to_json(),
        "batch": 1,
        "context": 1024,
        "fp32_margin": margin_stats(reference_records),
        "variants": {},
    }
    for name, options in variants.items():
        ledger, records = run(model, tokens, segments, **options)
        report["variants"][name] = {
            "pairs_vs_fp32": compare_pairs(
                reference_ledger, ledger, rows=1024, heads=cfg.heads
            ),
            "shortlists_vs_fp32": compare_shortlists(
                reference_records, records, calls_per_layer
            ),
        }

    # Context scaling for the two strongest explanations.
    scaling = []
    for length in (128, 256, 512, 1024):
        _, model_l, tokens_l, segments_l = build(length)
        ref_l, _ = run(model_l, tokens_l, segments_l, policy="fp32", quant="none", autocast=False)
        for name, options in (
            ("score_quant_bf16", dict(policy="fp32", quant="bf16", autocast=False)),
            ("native_bf16", dict(policy="fp32", quant="none", autocast=True)),
        ):
            var_l, _ = run(model_l, tokens_l, segments_l, **options)
            comparison = compare_pairs(
                ref_l, var_l, rows=length, heads=cfg.heads
            )
            scaling.append(
                {
                    "context": length,
                    "variant": name,
                    "pair_exact_rate": comparison["exact_rate"],
                    "different_set_rate": comparison["different_set_rate"],
                    "by_block_exact_rate": comparison["by_block_exact_rate"],
                }
            )
    report["context_scaling"] = scaling
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    summary = {
        "margin": report["fp32_margin"],
        "variants": {
            name: {
                "exact_rate": value["pairs_vs_fp32"]["exact_rate"],
                "by_block": value["pairs_vs_fp32"]["by_block_exact_rate"],
                "shortlist": {
                    layer: {
                        "set": row["group_set_equal_rate"],
                        "order": row["group_order_equal_rate"],
                        "top1": row["group_top1_equal_rate"],
                    }
                    for layer, row in value["shortlists_vs_fp32"]["by_layer"].items()
                },
            }
            for name, value in report["variants"].items()
        },
        "scaling": scaling,
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
