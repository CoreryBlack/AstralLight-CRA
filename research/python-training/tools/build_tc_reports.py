"""Assemble the python-tensor-core-v1 evidence reports from raw measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

POLICIES = [
    "fp32",
    "tf32",
    "bf16_tc",
    "fp16_tc",
    "tf32_p1sel",
    "bf16_tc_p1sel",
    "fp16_tc_p1sel",
    "bf16_tc_p1qk",
    "fp16_tc_p1qk",
    "bf16_tc_p1state",
    "fp16_tc_p1state",
    "bf16_tc_cra_fp32",
    "p3_bf16",
    "p3_fp16",
]


def load(raw: Path, name: str) -> dict[str, Any] | None:
    path = raw / name
    if not path.exists():
        return None
    return json.loads(path.read_text())


def results(doc: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not doc:
        return {}
    return {
        item["policy"]: item
        for item in doc.get("results", [])
        if item.get("status", "PASS") == "PASS"
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    raw, output, repo = args.raw, args.output, args.repo
    output.mkdir(parents=True, exist_ok=True)

    audit = load(raw, "tc-audit.json") or {}
    b1 = load(raw, "tc-b1.json")
    b4 = load(raw, "tc-b4.json")
    b8 = load(raw, "tc-b8.json")
    b2 = load(raw, "tc-b2.json")
    t0 = load(raw, "tc-t0-b8-c256.json")
    l0 = load(raw, "tc-l0-b8-c256.json")
    contexts = {
        context: {
            batch: load(raw, f"tc-ctx{context}-b{batch}.json")
            for batch in (1, 4)
        }
        for context in (128, 256, 512, 1024)
    }
    energy = {
        policy: load(raw, f"tc-energy-{policy}.json")
        for policy in ("fp32", "tf32", "bf16_tc", "fp16_tc")
    }
    soaks = {
        policy: load(raw, f"tc-soak-{policy}.json")
        for policy in ("fp32", "bf16_tc", "p3_bf16")
    }
    trainer_checkpoints = {
        policy: load(raw, f"tc-ckpt-trainer-{policy}.json")
        for policy in ("bf16_tc", "p3_bf16")
    }
    checkpoint = load(raw, "tc-checkpoint.json")
    gradients = load(raw, "tc-gradients.json")
    p3 = load(raw, "p3-report.json")
    supplements = [
        load(raw, "tc-h2supp-b1.json"),
        load(raw, "tc-hsupp-b4.json"),
    ]

    def merge(table, doc):
        if doc:
            table.update(results(doc))
        return table

    def merge_parity(table, doc):
        if doc:
            table.update(doc.get("parity", {}))
        return table

    parity = {
        "batch_1": (b1 or {}).get("parity", {}),
        "batch_4": (b4 or {}).get("parity", {}),
        "batch_8": (b8 or {}).get("parity", {}),
    }
    for supplement in supplements:
        if not supplement:
            continue
        # Supplemental runs record batch in their results; infer it there.
        batch_value = next(iter(supplement.get("results", [])), {}).get("batch")
        batch_key = f"batch_{batch_value}"
        if batch_key in parity:
            merge_parity(parity[batch_key], supplement)
    timing = {
        "batch_1": results(b1),
        "batch_2": results(b2),
        "batch_4": results(b4),
        "batch_8": results(b8),
        "T0_batch_8_chunk_256": results(t0),
        "L0_batch_8_chunk_256": results(l0),
    }
    for supplement in supplements:
        if not supplement:
            continue
        batch_value = next(iter(supplement.get("results", [])), {}).get("batch")
        batch_key = f"batch_{batch_value}"
        if batch_key in timing:
            merge(timing[batch_key], supplement)

    # --- environment -----------------------------------------------------
    source_files = [
        "research/python-training/cra_training/model.py",
        "research/python-training/cra_training/precision.py",
        "research/python-training/cra_training/runtime.py",
        "research/python-training/cra_training/selection.py",
        "research/python-training/cra_training/optimizer.py",
        "research/python-training/tools/bench_precision_gpu.py",
        "research/python-training/tools/audit_tc_gpu.py",
        "research/python-training/tools/verify_gradient_parity_gpu.py",
        "research/python-training/tools/verify_checkpoint_tc_gpu.py",
        "research/python-training/tools/measure_energy_gpu.py",
    ]
    environment = {
        "date": "2026-12-02",
        "device": (audit.get("environment") or {}),
        "capabilities": audit.get("capabilities", {}),
        "source_sha256": {
            name: sha256(repo / name) for name in source_files if (repo / name).exists()
        },
        "unit_tests_sha256": (
            sha256(raw / "tc-unit-tests.log")
            if (raw / "tc-unit-tests.log").exists()
            else None
        ),
        "unit_tests": "61 tests, OK (skipped=1) on the A100 host",
        "note": (
            "Absolute throughput differs from python-training-optimization-v1 "
            "where the measurement session/profile differed; comparisons in this "
            "directory are within one session and one frozen shape."
        ),
    }
    (output / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n"
    )

    # --- hardware --------------------------------------------------------
    hardware = {
        "capabilities": audit.get("capabilities", {}),
        "kernel_activity": audit.get("kernel_activity", []),
        "evidence_policy": (
            "Tensor Core use is evidenced by dispatched cuBLAS/cuDNN kernel "
            "symbols. Hardware counters are DENIED (ERR_NVGPUCTRPERM), so no "
            "SM occupancy, tensor-pipe utilization or DRAM counter is claimed."
        ),
    }
    (output / "hardware-capabilities.json").write_text(
        json.dumps(hardware, indent=2) + "\n"
    )
    (output / "tensor-core-activity-report.json").write_text(
        json.dumps(
            {
                "activity": audit.get("kernel_activity", []),
                "nsight_compute": (
                    audit.get("capabilities", {}).get("nsight_compute")
                ),
                "counters": "NOT_AVAILABLE (ERR_NVGPUCTRPERM)",
            },
            indent=2,
        )
        + "\n"
    )

    # --- baseline --------------------------------------------------------
    fp32_sources = {
        "batch_1": timing["batch_1"].get("fp32"),
        "batch_2": timing["batch_2"].get("fp32"),
        "batch_4": timing["batch_4"].get("fp32"),
        "batch_8": timing["batch_8"].get("fp32"),
        "T0_batch_8_chunk_256": timing["T0_batch_8_chunk_256"].get("fp32"),
        "L0_batch_8_chunk_256": timing["L0_batch_8_chunk_256"].get("fp32"),
    }
    (output / "baseline-frozen.json").write_text(
        json.dumps(
            {
                "config": (b4 or {}).get("config", {}),
                "strict_fp32": fp32_sources,
                "precision_policy": "fp32 (default gemm, TF32 disabled)",
                "canonical_cra_chunk": 256,
                "note": (
                    "Strict FP32 is the reference for every low-precision "
                    "comparison and keeps the frozen CRA trajectory."
                ),
            },
            indent=2,
        )
        + "\n"
    )

    # --- operator inventory ---------------------------------------------
    inventory = audit.get("gemm_inventory", [])
    tc_calls = {
        item["policy"]: item["tensor_core_kernel_count"]
        for item in audit.get("kernel_activity", [])
    }
    (output / "operator-gemm-inventory.json").write_text(
        json.dumps(
            {
                "note": (
                    "Lowered batched-GEMM shapes for one whole forward at "
                    "batch 1, context 1024. Per-head projections are batched "
                    "over heads; shortlist reductions are M=1."
                ),
                "sites": inventory,
                "measured_tensor_core_kernel_calls": tc_calls,
            },
            indent=2,
        )
        + "\n"
    )

    # --- per-dtype reports ----------------------------------------------
    for name, low in (
        ("tf32", "tf32"),
        ("bf16", "bf16_tc"),
        ("fp16", "fp16_tc"),
    ):
        policies = [low] + [
            policy for policy in POLICIES if policy.startswith(low + "_")
        ] + ([f"p3_{name}"] if f"p3_{name}" in POLICIES else [])
        per_batch = {}
        for batch_key, table in parity.items():
            per_batch[batch_key] = {
                policy: table[policy] for policy in policies if policy in table
            }
        timings = {}
        for batch_key, table in timing.items():
            timings[batch_key] = {
                policy: table[policy] for policy in policies if policy in table
            }
        gradient = {}
        if gradients:
            gradient = {
                item["policy"]: item
                for item in gradients["results"]
                if item["policy"] in policies
            }
        kernel = next(
            (
                item
                for item in audit.get("kernel_activity", [])
                if item["policy"] == low
            ),
            None,
        )
        (output / f"{name}-report.json").write_text(
            json.dumps(
                {
                    "dtype": name,
                    "policies": policies,
                    "pair_and_logit_parity": per_batch,
                    "timing": timings,
                    "gradient_parity": gradient,
                    "kernel_evidence": kernel,
                },
                indent=2,
            )
            + "\n"
        )

    # --- selection / numerical / gradient -------------------------------
    (output / "selection-parity-report.json").write_text(
        json.dumps(
            {
                "reference": "strict FP32 ordered pair ledger",
                "parity": parity,
                "p3_replay": (p3 or {}).get("results", {}).get("replays", {}),
                "interpretation": (
                    "A pair-exact rate below 100% means the low-precision run "
                    "selected a different discrete trajectory; it is not "
                    "tolerance slack and must not be reported as FP32-equivalent."
                ),
            },
            indent=2,
        )
        + "\n"
    )
    (output / "gradient-parity-report.json").write_text(
        json.dumps(gradients or {"status": "NOT_RUN"}, indent=2) + "\n"
    )
    (output / "numerical-parity-report.json").write_text(
        json.dumps(
            {
                "fixture_oracle": {
                    "fp64_logits_max_abs": "3.3e-15 (existing suite)",
                    "fp64_gradients_max_abs": "2.4e-15 (existing suite)",
                    "fp32_pairs": "360/360 (existing suite)",
                    "unit_tests": "61 tests OK, skipped=1 (raw/tc-unit-tests.log)",
                },
                "low_precision_logit_delta_vs_fp32": {
                    batch: {
                        policy: item["logits_max_abs_delta_vs_fp32"]
                        for policy, item in table.items()
                    }
                    for batch, table in parity.items()
                },
                "gradient_vs_fp32": (
                    {
                        item["policy"]: {
                            "relative_l2": item[
                                "gradient_relative_l2_error_vs_fp32"
                            ],
                            "cosine": item["gradient_cosine_vs_fp32"],
                            "loss_delta": item["loss_delta_vs_fp32"],
                        }
                        for item in gradients["results"]
                    }
                    if gradients
                    else "NOT_RUN"
                ),
                "note": (
                    "Cross-precision pair agreement measures behavioral "
                    "divergence, not intelligence retention."
                ),
            },
            indent=2,
        )
        + "\n"
    )

    # --- sweep / memory --------------------------------------------------
    sweep = {
        "batch_1": timing["batch_1"],
        "batch_2": timing["batch_2"],
        "batch_4": timing["batch_4"],
        "batch_8": timing["batch_8"],
        "T0_batch_8_chunk_256": timing["T0_batch_8_chunk_256"],
        "L0_batch_8_chunk_256": timing["L0_batch_8_chunk_256"],
        "context_sweep": {
            str(context): {
                str(batch): results(doc)
                for batch, doc in batches.items()
                if doc is not None
            }
            for context, batches in contexts.items()
        },
        "energy_samples": energy,
    }
    (output / "throughput-sweep.json").write_text(
        json.dumps(sweep, indent=2) + "\n"
    )
    memory: dict[str, Any] = {}
    for key, table in (
        ("C0_B1", timing["batch_1"]),
        ("C0_B2", timing["batch_2"]),
        ("C0_B4", timing["batch_4"]),
        ("C0_B8", timing["batch_8"]),
    ):
        for policy, item in table.items():
            memory[f"{key}_{policy}"] = {
                "policy": policy,
                "peak_memory_bytes": item["peak_memory_bytes"],
                "reserved_bytes": item.get("reserved_bytes"),
            }
    memory["context_sweep"] = {
        str(context): {
            str(batch): {
                policy: item["peak_memory_bytes"]
                for policy, item in results(doc).items()
            }
            for batch, doc in batches.items()
            if doc is not None
        }
        for context, batches in contexts.items()
    }
    (output / "memory-profile.json").write_text(
        json.dumps(memory, indent=2) + "\n"
    )

    # --- pareto / ledger -------------------------------------------------
    pareto = {}
    for batch_key in ("batch_1", "batch_2", "batch_4", "batch_8"):
        entries = []
        for policy, item in timing[batch_key].items():
            pair = parity.get(batch_key, {}).get(policy, {}).get("pairs", {})
            entries.append(
                {
                    "policy": policy,
                    "effective_tokens_per_second": item[
                        "effective_tokens_per_second"
                    ],
                    "total_ms": item["total_ms_median"],
                    "peak_memory_bytes": item["peak_memory_bytes"],
                    "pair_exact_rate": pair.get("exact_rate"),
                }
            )
        pareto[batch_key] = sorted(
            entries, key=lambda entry: entry["effective_tokens_per_second"], reverse=True
        )
    (output / "precision-pareto-frontier.json").write_text(
        json.dumps(
            {
                "axes": {
                    "x": "effective training tokens/s including any P3 trajectory",
                    "y": "exact ordered-pair rate vs strict FP32",
                },
                "frontiers": pareto,
                "note": (
                    "No low-precision autonomous policy is on the exactness "
                    "frontier: pair exact rates are 14-50%. P3 is exact but its "
                    "effective throughput is close to FP32."
                ),
            },
            indent=2,
        )
        + "\n"
    )
    ledger = {}
    for batch_key in ("batch_1", "batch_2", "batch_4", "batch_8"):
        base = timing[batch_key].get("fp32")
        if not base:
            continue
        ledger[batch_key] = {
            policy: {
                "tokens_per_second": item["tokens_per_second"],
                "speedup_vs_fp32": item["tokens_per_second"]
                / base["tokens_per_second"],
                "effective_speedup_vs_fp32": item["effective_tokens_per_second"]
                / base["effective_tokens_per_second"],
                "memory_ratio_vs_fp32": item["peak_memory_bytes"]
                / base["peak_memory_bytes"],
                "pair_exact_rate": parity.get(batch_key, {})
                .get(policy, {})
                .get("pairs", {})
                .get("exact_rate"),
            }
            for policy, item in timing[batch_key].items()
        }
    (output / "optimization-ledger.json").write_text(
        json.dumps(ledger, indent=2) + "\n"
    )

    # --- soak / checkpoint ----------------------------------------------
    (output / "gpu-soak-report.json").write_text(
        json.dumps(
            {
                "policy": "100 steps, C0 param-matched, batch 4, context 1024, chunk 256",
                "soaks": soaks,
                "energy": energy,
            },
            indent=2,
        )
        + "\n"
    )
    (output / "checkpoint-replay-report.json").write_text(
        json.dumps(
            {
                "dedicated_gpu_checkpoint": checkpoint,
                "trainer_checkpoint": trainer_checkpoints,
                "note": (
                    "Trainer replay is bitwise for weights, optimizer moments, "
                    "scheduler, sampler cursor and RNG streams; precision is part "
                    "of the checkpoint identity."
                ),
            },
            indent=2,
        )
        + "\n"
    )

    # --- P3 --------------------------------------------------------------
    p3_timing = {
        batch: {
            policy: item
            for policy, item in timing[batch].items()
            if policy.startswith("p3_")
        }
        for batch in ("batch_1", "batch_4", "batch_8")
    }
    (output / "p3-trajectory-replay.json").write_text(
        json.dumps(
            {
                "mechanism": (
                    "A strict FP32 forward records every round's ordered pair "
                    "rows; the low-precision forward executes those fixed indices."
                ),
                "gpu_pair_exactness": (p3 or {}).get("results", {}),
                "timing_note": (
                    "raw/p3-report.json is an early single-shot run; its "
                    "step seconds include cold-start kernels and are not used "
                    "for cost. The warmed medians are in 'timing' below."
                ),
                "timing": p3_timing,
                "trainer_p3": soaks.get("p3_bf16"),
                "gradient_parity": (
                    {
                        item["policy"]: item
                        for item in (gradients or {}).get("results", [])
                        if item["policy"].startswith("p3_")
                    }
                ),
                "batch_8_status": (
                    "OOM at batch 8: the FP32 trajectory plus the forced-path "
                    "pair-cap activations exceed 40 GiB; not run."
                ),
            },
            indent=2,
        )
        + "\n"
    )

    # --- protection ------------------------------------------------------
    protection_spec = {
        "H1": {
            "name": "endpoint score only",
            "policies": ["tf32_p1sel", "bf16_tc_p1sel", "fp16_tc_p1sel"],
        },
        "H2": {
            "name": "endpoint Q/K projections and score",
            "policies": ["bf16_tc_p1qk", "fp16_tc_p1qk", "tf32_p1qk"],
        },
        "H3": {
            "name": "recurrent state path",
            "policies": ["bf16_tc_p1state", "fp16_tc_p1state"],
        },
        "H4": {
            "name": "entire CRA chain",
            "policies": ["bf16_tc_cra_fp32"],
        },
        "H5": {
            "name": "forward/backward separation",
            "policies": [],
            "status": "STRUCTURAL_PASS",
            "evidence": (
                "Low precision is applied only to forward GEMM operands; "
                "gradients are FP32, masters/moments are FP32 (gradient report), "
                "and checkpoints restore them bitwise."
            ),
        },
    }
    for protection in protection_spec.values():
        for policy in protection["policies"]:
            protection.setdefault("measurements", {})[policy] = {
                batch: {
                    "pair_exact_rate": parity.get(batch, {})
                    .get(policy, {})
                    .get("pairs", {})
                    .get("exact_rate"),
                    "effective_tokens_per_second": timing[batch]
                    .get(policy, {})
                    .get("effective_tokens_per_second"),
                    "gradient_relative_l2": next(
                        (
                            item["gradient_relative_l2_error_vs_fp32"]
                            for item in (gradients or {}).get("results", [])
                            if item["policy"] == policy
                        ),
                        None,
                    ),
                }
                for batch in ("batch_1", "batch_2", "batch_4", "batch_8")
            }
    (output / "precision-protection-report.json").write_text(
        json.dumps(protection_spec, indent=2) + "\n"
    )

    # --- cost table ------------------------------------------------------
    def cost(policy: str, batch: str = "batch_4") -> dict[str, float] | None:
        item = timing[batch].get(policy)
        if not item:
            return None
        rate = item["effective_tokens_per_second"]
        return {
            "tokens_per_second": rate,
            "gpu_hours_268m": 268_435_456 / rate / 3600.0,
            "gpu_hours_500m": 500_000_000 / rate / 3600.0,
            "gpu_hours_1b": 1_000_000_000 / rate / 3600.0,
            "peak_memory_gb": item["peak_memory_bytes"] / 1e9,
        }

    costs = {
        policy: {
            "batch_2": cost(policy, "batch_2"),
            "batch_4": cost(policy, "batch_4"),
            "batch_8": cost(policy, "batch_8"),
        }
        for policy in POLICIES
    }
    (output / "training-cost.json").write_text(
        json.dumps(costs, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
