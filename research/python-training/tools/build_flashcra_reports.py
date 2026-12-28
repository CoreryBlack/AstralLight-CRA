"""Collect FlashCRA evidence without importing Torch or executing raw artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def correlate_gemms(events):
    """Join kernel and ATen events by external ID; retain missing correlations."""
    phases = [(e["ts"], e["ts"] + e["dur"], e["name"].rsplit("/", 1)[-1]) for e in events
              if e.get("cat") == "user_annotation" and e.get("name", "").startswith("flashcra/")]
    by_id = {}
    for e in events:
        meta = e.get("args", {})
        if e.get("cat") == "kernel" and "External id" in meta:
            by_id.setdefault(meta["External id"], []).append(e)
    rows = {}
    for e in events:
        name, meta = e.get("name"), e.get("args", {})
        if e.get("cat") != "cpu_op" or name not in {"aten::mm", "aten::bmm"}:
            continue
        dims, strides, dtypes = (tuple(map(tuple, meta.get("Input Dims", [])[:2])),
                                 tuple(map(tuple, meta.get("Input Strides", [])[:2])),
                                 tuple(meta.get("Input type", [])[:2]))
        if len(dims) != 2 or any(len(dim) < 2 for dim in dims):
            continue
        phase = next((phase for start, end, phase in phases if start <= e["ts"] <= end), "unassigned")
        a, b = dims
        batch, m, n, k = math.prod(a[:-2]), a[-2], b[-1], a[-1]
        sig = phase, name, dims, strides, dtypes
        row = rows.setdefault(sig, dict(phase=phase, operation=name, operands=dims, strides=strides,
                              dtypes=dtypes, M=m, N=n, K=k, batch=batch, operator_calls=0,
                              correlated_calls=0, kernel_us=0., host_us=0., kernel_symbols=Counter(),
                              flops_per_call=2 * batch * m * n * k))
        row["operator_calls"] += 1
        row["host_us"] += e["dur"]
        kernels = by_id.get(meta.get("External id"), [])
        if kernels:
            row["correlated_calls"] += 1
        for kernel in kernels:
            row["kernel_us"] += kernel["dur"]
            row["kernel_symbols"][kernel["name"]] += 1
    result = list(rows.values())
    for row in result:
        row["kernel_symbols"] = row["kernel_symbols"].most_common()
    return sorted(result, key=lambda row: row["kernel_us"], reverse=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", type=Path, required=True)
    args = p.parse_args()
    root = args.evidence
    raw = root / "raw"
    final = raw / "final"
    strict = raw / "strict"
    capacity = raw / "capacity"
    finalists = raw / "finalists"
    batches = (raw, final, strict, capacity, finalists)

    def load(path):
        return json.loads(path.read_text())

    def write(name, data):
        (root / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    def artifacts(pattern, location=raw):
        return {str(path.relative_to(root)): load(path) for path in sorted(location.glob(pattern))}

    def collected(pattern):
        return {path: obj for folder in batches for path, obj in artifacts(pattern, folder).items()}

    def compact(records):
        return {path: {k: v for k, v in d.items() if k not in {"gradients_max_abs_by_name", "history"}}
                for path, d in records.items()}

    eager = {path: obj for path, obj in artifacts("eager-*.json").items() if "samples" in obj}
    baseline = eager["raw/eager-C0-b4-fp32.json"]
    write("baseline-frozen.json", dict(status="MEASURED", revision=(raw / "git-revision.txt").read_text().strip(),
          canonical_cra_chunk=256, provenance=["raw/git-status.txt", "raw/git-dirty.diff",
             "raw/frozen-sources.sha256", "raw/frozen-eager-model.py.txt", "raw/preflight.log"], step=eager))
    write("environment.json", dict(device_preflight=(raw / "preflight.log").read_text(),
          postflight=(raw / "postflight.log").read_text() if (raw / "postflight.log").exists() else None,
          operation_id="python-flashcra-v1", scope="isolated A100 synthetic research; no formal pretraining",
          network="authorized existing SSH pin, one A100 only", commands=[
              "raw/final/run-index.tsv", "raw/capacity/run-index.tsv", "raw/strict/run-index.tsv",
              "raw/finalists/run-index.tsv"],
          final_source_hashes="raw/final-sources.sha256", torch_flags={"strict_fp32_tf32": False,
          "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, no_hardware_counter_claim=True,
          fastf32_dispatch_evidence="raw/sdpa-installed-math-dispatch.txt"))

    def effective_arithmetic(d):
        cfg = d["args"]
        variant = cfg["variant"]
        if variant in {"dense-sdpa", "online", "split-vjp", "combined-split",
                       "combined-split-all", "combined-memory"}:
            return "FP32 storage; Efficient SDPA uses CUTLASS FastF32 on this SM80 build"
        return "strict_fp32" if cfg["precision"] == "fp32" else cfg["precision"]

    profiles = collected("*.profile.json")
    dispatch = {}
    inventory = {}
    timings = {}
    saved = {}
    for path, d in profiles.items():
        trace = root / path.replace(".profile.json", ".trace.json.gz")
        gemms = d["aten_gemms"]
        # Operand-I/O is a mathematical signature metric, not measured DRAM.
        for entry in gemms:
            ai = entry["flops"] / entry["operand_io_floor_bytes"]
            entry.update(arithmetic_intensity=ai, nominal_fp32_bound_tflops=min(19.5, 1.555 * ai))
        inventory[path] = gemms
        row = {k: d[k] for k in ("kernel_launches", "top_kernel_symbols", "cpu_synchronizations", "operators")}
        if trace.exists():
            with gzip.open(trace, "rt") as fd:
                events = json.load(fd)["traceEvents"]
            counts = Counter(e["name"] for e in events if e.get("cat") == "kernel")
            row["kineto_kernel_events"] = sum(counts.values())
            row["kernel_symbols"] = counts.most_common(30)
            tc = [(name, count) for name, count in counts.most_common()
                  if re.search(r"tensorop|s16816|s1688|s161616|wmma|nvjet.*bf16", name, re.I)
                  and "simt" not in name.lower()]
            row["recognized_tc_gemm_symbols"] = tc
            row["recognized_tc_gemm_launches"] = sum(count for _, count in tc)
            row["trace"] = str(trace.relative_to(root))
            timings[path] = correlate_gemms(events)
            del events
        dispatch[path] = row
        saved[path] = {k: d[k] for k in ("saved_tensor_logical_bytes", "saved_tensor_shapes")}
    write("operator-inventory.json", dict(method="observed lowered ATen mm/bmm, not inferred from source einsum",
          signatures=inventory, trace_correlated_timings=timings, traces="kernel-dispatch-report.json"))
    write("kernel-dispatch-report.json", dict(count_definition="Chrome/Kineto cat=kernel; CUDA events fallback in raw profile",
          status="MEASURED", profiles=dispatch))
    groups, cols, k = 4 * 256 * 8 * 3, 1024, 8
    probe = strict / "ncu-probe.json"
    counters = load(probe) if probe.exists() else {"status": "NOT_RUN"}
    write("memory-traffic-report.json", dict(measured_hbm_bytes={"status": "NOT_RUN", "probe": counters},
          model_allocations=dict(groups_last_chunk=groups, eager_full_score_bytes_per_role=4 * groups * cols,
          tiled_workspace_bytes_per_role=8 * groups * (cols // 64) * k,
          score_key_workspace_bytes_per_role=8 * groups * (cols // 128) * k,
          eliminated_relation_onehots_bytes_per_chunk=2 * groups * 16 * k * 4,
          note="single materialization estimates only; not HBM transfer counts, allocator peaks or speedups"),
          saved_tensor_observations=saved))

    parity = collected("parity-*.json")
    summaries = compact(parity)
    write("selection-parity-report.json", dict(status="MEASURED", model=summaries,
          adversarial=load(raw / "endpoint-stress.json"),
          standalone_context_probes=collected("endpoint-stress-t*.json"), production_default="Eager",
          algorithm="score descending, then original ordinal ascending; full ordered reads"))
    write("numerical-parity-report.json", dict(status="MEASURED", rows=summaries,
          original_fp32_absolute_threshold=2e-5, original_loss_threshold=1e-5,
          width8="archived independent oracle", unsupported=["arbitrary nonfinite state", "formal data"] ))
    write("gradient-parity-report.json", dict(status="MEASURED", rows=parity,
          position_vjp_input_gradients="FP64 directional finite difference in tests/test_flashcra.py",
          missing="full-model embedding-input VJP and per-round gate VJP beyond all-parameter checks NOT_RUN"))

    bench = {path: obj for path, obj in collected("bench-*.json").items() if "samples" in obj}
    for d in (*eager.values(), *bench.values()):
        d["effective_arithmetic"] = effective_arithmetic(d)
    trainer = {**collected("trainer-*.json"), **collected("soak*-*.json")}
    accum = collected("accum-*.json")
    contexts = collected("context-*.json")
    for d in (*trainer.values(), *accum.values(), *contexts.values()):
        d["effective_arithmetic"] = effective_arithmetic(d)
    power = {}
    for path in sorted(p for folder in batches for p in folder.glob("*.power.csv")):
        rows = list(csv.reader(path.read_text().splitlines()))
        # No synchronized power instrumentation; restrict to busy samples.
        measured = [(float(r[1]), float(r[2])) for r in rows if len(r) >= 6 and float(r[2]) >= 50]
        if measured:
            result = trainer.get(str(path.relative_to(root)).replace(".power.csv", ".json"))
            watts = statistics.mean(w for w, _ in measured)
            power[str(path.relative_to(root))] = dict(busy_samples=len(measured), mean_watts=watts,
                mean_gpu_util_pct=statistics.mean(pct for _, pct in measured),
                joules_per_token_proxy=watts / result["tokens_per_second"] if result else None,
                note="2 Hz unsynchronized busy-only samples; not integrated energy or TC utilization")
    gaps = {"T2048_T4096": "NOT_RUN: frozen maximum context is 1024",
            "B16_T1024": "Only memory-remat modes considered after preflight; Eager and speed modes NOT_RUN",
            "full_cartesian_context_batch_precision_grid": "PARTIAL: budgeted contexts and fixed effective-batch tests",
            "FP16": "NOT_RUN: no accepted loss scaler"}
    write("throughput-sweep.json", dict(status="PARTIAL", synthetic_steps={**eager, **bench, **contexts},
          packed_trainer=compact({**trainer, **accum}), sampled_power=power, gaps=gaps,
          independent_process_per_config=True))
    write("context-scaling.json", dict(status="PARTIAL", measurements=contexts,
          context_1024="throughput-sweep.json", gaps=gaps))
    write("batch-scaling.json", dict(status="PARTIAL", fixed_effective_eight_rows=compact(accum),
          parity_limit="existing Trainer averages microbatch means; sample-weighted objective across B with differing supervision was not tested",
          b16_short=bench.get("raw/final/bench-final-b16-t256.json"),
          b16_full=[d for path, d in bench.items() if "b16" in path and d["args"]["context"] == 1024], gaps=gaps))
    write("optimization-ablation.json", dict(status="MEASURED", baseline=baseline, steps=bench,
          interpretation="before/after code variants; JSON medians are derived from same-shape wall times, not historical baselines",
          new_costs=dict(tiled_score="Triton; compiler warmup includes initial JIT",
                         split_vjp="Efficient SDPA first-order adjoint recomputation",
                         scatter="differentiable PyTorch scatter to unique rank cells"),
          rejected={"online": "formal ordered ledger and logit tolerance FAIL"}))
    write("mixed-precision-report.json", dict(status="PARTIAL", same_policy={p: d for p, d in parity.items() if "parity-tc-" in p},
          step={p: d for p, d in bench.items() if "-tc-" in p or "mixed-" in p},
          frozen_catalog_changed=False, fp16={"status": "NOT_RUN", "reason": "no accepted loss scaling"},
          adaptive_certificate={"status": "NOT_RUN", "reason": "optional branch; no complete hidden-state error bounds"}))
    points = [dict(artifact=p, precision=d["effective_arithmetic"], batch=d["args"]["batch"],
                   variant=d["args"]["variant"], tokens_per_second=d["tokens_per_second"],
                   peak_allocated=d["peak_allocated"])
              for p, d in {**eager, **bench}.items() if d["args"]["arm"] == "C0" and d["args"]["context"] == 1024]
    frontiers = {}
    for point in points:
        key = f'{point["precision"]}:B{point["batch"]}'
        frontiers.setdefault(key, []).append(point)
    for key, rows in frontiers.items():
        frontiers[key] = [r for r in rows if not any(q["tokens_per_second"] >= r["tokens_per_second"]
            and q["peak_allocated"] <= r["peak_allocated"] and (q["tokens_per_second"] > r["tokens_per_second"]
            or q["peak_allocated"] < r["peak_allocated"]) for q in rows)]
    write("precision-pareto-frontier.json", dict(status="MEASURED", objective_axes=["throughput", "allocated peak"],
          points=points, raw_measured_pareto_by_policy_and_batch=frontiers,
          acceptance="Some data points were rejected or lack recovery evidence. This is not an accepted-policy frontier; filter selection-parity-report and checkpoint first."))

    p3 = artifacts("p3-*.json")
    a, b = p3["raw/p3-eager-b4.json"], p3["raw/p3-p3-remat-b4.json"]
    write("p3-memory-optimization.json", dict(status="MEASURED", rows=p3,
          same_B4_final_weights=a.get("weights_after") == b.get("weights_after"),
          same_B4_gradients=a.get("gradient_after") == b.get("gradient_after"),
          note="separate fresh FP32 no-grad trajectory every step, no low-precision shared state"))
    write("checkpoint-replay-report.json", dict(measurements=collected("checkpoint-*.json"),
          cross_device="NOT_RUN", cross_backend="NOT_RUN", sudden_power_loss="NOT_RUN",
          commands_and_exits="raw/final/run-index.tsv"))
    write("gpu-soak-report.json", dict(runs={p: d for p, d in trainer.items() if "soak" in p or "trainer-tc" in p},
          sampled_power=power, extended_1000="NOT_RUN: budget bounded to 100", allocator_identity="same PyTorch process",
          nonfinite_recovery="NOT_RUN"))
    prefill = collected("prefill-*.json")
    for d in prefill.values():
        d["effective_arithmetic"] = effective_arithmetic({"args": {"variant": d["variant"], "precision": "fp32"}})
    write("inference-benchmark.json", dict(status="PARTIAL", prefill=prefill,
          incremental_decode="NOT_RUN: this Python decoder has no incremental or KV-cache API",
          ttft_service="NOT_RUN", inter_token_latency="NOT_RUN", self_regressive_service="NOT_RUN"))
    costs = {p: dict(tokens_per_second=d["tokens_per_second"], arithmetic=d["effective_arithmetic"],
                    gpu_hours={str(n): n / d["tokens_per_second"] / 3600 for n in (268_435_456, 500_000_000, 1_000_000_000)})
             for p, d in trainer.items() if d.get("status") == "PASS"}
    write("training-cost-data.json", dict(status="ESTIMATE", packed_trainer=costs))

    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}\n"
                                             for path in paths))


if __name__ == "__main__":
    main()
