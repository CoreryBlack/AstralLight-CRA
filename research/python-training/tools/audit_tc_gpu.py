"""A100 Tensor Core capability audit and kernel-level activity evidence.

Hardware performance counters (Nsight Compute / CUPTI) are unavailable in this
container, so Tensor Core use is evidenced by the cuBLAS/cuDNN kernel symbols
that PyTorch dispatches (for example ``ampere_s16816gemm_bf16`` or
``cutlass_80_tensorop_s1688gemm``), not by SM instruction counters.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")
TC_PATTERN = re.compile(r"(tensorop|16816|s1688|wmma|s161616)", re.I)
SIMT_PATTERN = re.compile(r"simt", re.I)
GEMM_PATTERN = re.compile(r"(gemm|cutlass|nvjet)", re.I)


def matmul_error(dtype: torch.dtype, tf32: bool | None = None) -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(1234)
    left = torch.randn(256, 256, generator=generator)
    right = torch.randn(256, 256, generator=generator)
    reference = left.double() @ right.double()
    previous = torch.backends.cuda.matmul.allow_tf32
    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        result = (left.to(DEVICE).to(dtype) @ right.to(DEVICE).to(dtype)).float().cpu()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    return {
        "dtype": str(dtype),
        "allow_tf32": tf32,
        "finite": bool(torch.isfinite(result).all()),
        "max_abs_error": float((result.double() - reference).abs().max()),
        "relative_frobenius_error": float(
            (result.double() - reference).norm() / reference.norm()
        ),
    }


def nvidia_smi(query: str) -> str | None:
    try:
        return subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout.strip()
    except Exception:
        return None


def ncu_probe() -> dict[str, Any]:
    """Report whether hardware counters are actually accessible."""

    binary = shutil.which("ncu")
    if not binary:
        return {"binary": "NOT_AVAILABLE", "counters": "NOT_AVAILABLE"}
    try:
        version = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=20
        ).stdout.splitlines()
    except Exception as error:  # pragma: no cover - environment dependent
        return {"binary": binary, "version": None, "error": str(error)}
    probe = (
        "import torch\n"
        "a=torch.randn(256,256,device='cuda',dtype=torch.bfloat16)\n"
        "b=torch.randn(256,256,device='cuda',dtype=torch.bfloat16)\n"
        "c=a@b\n"
        "torch.cuda.synchronize()\n"
    )
    try:
        result = subprocess.run(
            [
                binary,
                "--metrics",
                "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
                "--launch-count",
                "1",
                "python3",
                "-c",
                probe,
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        output = result.stdout + result.stderr
        counters = (
            "DENIED"
            if "ERR_NVGPUCTRPERM" in output
            else ("AVAILABLE" if result.returncode == 0 else "ERROR")
        )
        return {
            "binary": binary,
            "version": version[3] if len(version) > 3 else version,
            "counters": counters,
            "returncode": result.returncode,
            "detail": output.strip().splitlines()[-1] if output.strip() else None,
        }
    except Exception as error:  # pragma: no cover - environment dependent
        return {"binary": binary, "counters": "ERROR", "error": str(error)}


def capabilities() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    checks = {
        "fp64": matmul_error(torch.float64),
        "fp32_strict": matmul_error(torch.float32, tf32=False),
        "tf32": matmul_error(torch.float32, tf32=True),
        "fp16": matmul_error(torch.float16),
        "bf16": matmul_error(torch.bfloat16),
    }
    return {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "total_memory_bytes": props.total_memory,
        "driver_version": nvidia_smi("driver_version"),
        "clocks_sm": nvidia_smi("clocks.sm"),
        "clocks_mem": nvidia_smi("clocks.mem"),
        "power_draw_w": nvidia_smi("power.draw"),
        "power_limit_w": nvidia_smi("power.limit"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "tf32_available": checks["tf32"]["finite"]
        and checks["tf32"]["max_abs_error"] > 0.0,
        "bf16_eps": torch.finfo(torch.bfloat16).eps,
        "fp16_eps": torch.finfo(torch.float16).eps,
        "fp32_eps": torch.finfo(torch.float32).eps,
        "fp64_eps": torch.finfo(torch.float64).eps,
        "matmul_checks": checks,
        "nsight_compute": ncu_probe(),
        "nsys": shutil.which("nsys") or "NOT_AVAILABLE",
        "platform": platform.platform(),
    }


def build(batch: int, context: int):
    cfg = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=77)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(78)
    tokens = torch.randint(0, cfg.vocab, (batch, context), generator=generator).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    return cfg, model, tokens, segments, labels


def kernel_activity(
    cfg, model, tokens, segments, labels, optimizer, policy: str
) -> dict[str, Any]:
    def step():
        for parameter in model.parameters():
            parameter.grad = None
        logits, _ = model(tokens, segments, backend=Backend(policy))
        loss = causal_loss(logits, labels)
        loss.backward()
        optimizer.step(1e-4)

    step()
    step()
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
    ) as activity:
        step()
        torch.cuda.synchronize()
    averages = activity.key_averages()
    kernels = [
        {
            "name": item.key,
            "count": item.count,
            "device_time_us": item.device_time_total,
        }
        for item in averages
        if item.device_time_total > 0
    ]
    kernels.sort(key=lambda item: item["device_time_us"], reverse=True)
    gemm_kernels = [item for item in kernels if GEMM_PATTERN.search(item["name"])]
    tc_kernels = [
        item
        for item in gemm_kernels
        if TC_PATTERN.search(item["name"]) and not SIMT_PATTERN.search(item["name"])
    ]
    events = list(activity.events())
    synchronizations = sum(
        1
        for event in events
        if event.name
        in {"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync"}
    )
    return {
        "policy": policy,
        "kernel_count": len(kernels),
        "total_device_time_us": sum(item["device_time_us"] for item in kernels),
        "gemm_kernel_count": sum(item["count"] for item in gemm_kernels),
        "tensor_core_kernel_count": sum(item["count"] for item in tc_kernels),
        "tensor_core_kernel_symbols": tc_kernels[:10],
        "top_gemm_kernels": gemm_kernels[:10],
        "top_kernels": kernels[:15],
        "synchronization_ops": synchronizations,
        "hardware_counters": "NOT_AVAILABLE",
    }


def gemm_inventory(cfg, batch: int, context: int) -> list[dict[str, Any]]:
    """Every linear-algebra site with its lowered batched-GEMM shape.

    ``head_linear_shared`` flattens to one GEMM (N includes all heads).
    ``head_linear_perhead``/the per-head einsums lower to a batched GEMM with
    the head as batch and a per-head N.  The shortlist read/aggregation steps
    are ``M=1`` batched matvecs: they have no Tensor Core tile to fill, which is
    why they are called out separately.  ``batch`` is the number of invocations
    of that shape in one forward pass.
    """

    width = cfg.width
    heads = cfg.heads
    head_width = cfg.head_width
    relation = cfg.relation
    slot_width = cfg.slot_width
    slots = cfg.slots
    shortlist = cfg.shortlist
    rows = batch * context
    chunk = 256
    chunk_count = (context + chunk - 1) // chunk
    rounds = cfg.rounds
    cra_blocks = len([index for index in cfg.selected if index <= cfg.blocks])
    dense_blocks = cfg.blocks - cra_blocks
    entries: list[dict[str, Any]] = []

    def add(
        name: str,
        m: int,
        n: int,
        k: int,
        batch_count: int,
        note: str = "",
    ) -> None:
        entries.append(
            {
                "site": name,
                "M": m,
                "N": n,
                "K": k,
                "batch": batch_count,
                "flops_per_forward": 2 * m * n * k * batch_count,
                "m_alignment_16": m % 16 == 0,
                "n_alignment_8": n % 8 == 0,
                "k_alignment_8": k % 8 == 0,
                "tensor_core_viable": m >= 16 and n >= 8 and k >= 8,
                "note": note,
            }
        )

    # Shared projections: one GEMM with all heads in N.
    add("lm_head", rows, cfg.vocab, width, 1, "last block only")
    add("ffn_gate", rows, cfg.ffn, width, cfg.blocks, "12 blocks")
    add("ffn_up", rows, cfg.ffn, width, cfg.blocks, "12 blocks")
    add("ffn_down", rows, width, cfg.ffn, cfg.blocks, "12 blocks")
    add("dense_qkv", rows, heads * 3 * head_width, width, dense_blocks, "9 dense blocks")
    add("dense_out", rows, width, width, dense_blocks, "9 dense blocks")
    add("cra_qkv_init", rows, heads * (3 * head_width + slot_width), width, cra_blocks, "3 CRA blocks")

    # Per-head projections: batch = heads, M = rows (or rows*slots), N per head.
    add("cra_left_right", rows, 2 * relation, head_width, heads * cra_blocks, "batch = heads")
    add(
        "cra_x_proj",
        rows,
        relation + 1 + 2 * slot_width,
        width,
        heads * cra_blocks,
        "pair query/gate/write/pool from x",
    )
    add(
        "cra_state_proj",
        rows * slots,
        head_width + relation + 1 + slot_width,
        slot_width,
        heads * rounds * cra_blocks,
        "state -> query/gate/write",
    )
    add(
        "cra_write_read_proj",
        rows * slots,
        2 * slot_width,
        head_width,
        heads * rounds * cra_blocks,
        "read -> write gate/delta",
    )
    add(
        "cra_pool_state",
        rows * slots,
        head_width,
        slot_width,
        heads * cra_blocks,
        "state -> pool projection",
    )

    # Attention scores/reads: batch = B*H (slots folded into M).
    add("dense_scores", chunk, context, head_width, batch * heads * chunk_count * dense_blocks, "bmm")
    add("dense_read", chunk, head_width, context, batch * heads * chunk_count * dense_blocks, "bmm")
    add(
        "cra_scores",
        chunk * slots,
        context,
        head_width,
        batch * heads * chunk_count * rounds * 2 * cra_blocks,
        "two roles; bmm",
    )
    add(
        "cra_read",
        chunk * slots,
        head_width,
        context,
        batch * heads * chunk_count * rounds * 2 * cra_blocks,
        "two roles; bmm",
    )

    # Pair path: L x L is below the 16-wide WMMA tile; reductions are M=1.
    pair_groups = batch * chunk * heads * slots * chunk_count * rounds * cra_blocks
    add(
        "cra_pair_logits",
        shortlist,
        shortlist,
        relation,
        pair_groups,
        "L=8 x L=8: below the 16-wide tile",
    )
    add(
        "cra_shortlist_reductions",
        1,
        slot_width,
        shortlist,
        pair_groups * 4,
        "M=1 matvecs: weighted left/right values and feature",
    )
    add(
        "cra_pair_read",
        1,
        head_width,
        2 * head_width + relation,
        pair_groups,
        "M=1 pair-value projection",
    )
    add(
        "cra_pair_matrix",
        shortlist,
        shortlist,
        shortlist,
        pair_groups,
        "outer-product pair matrix",
    )
    add("cra_output", rows, width, width, cra_blocks, "CRA block output")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument(
        "--policies", default="fp32,tf32,bf16_tc,fp16_tc"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")

    cfg, model, tokens, segments, labels = build(args.batch, args.context)
    optimizer = AdamW(list(model.named_parameters()), AdamWConfig(), validate=False)
    policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    activity = []
    for policy in policies:
        activity.append(
            kernel_activity(cfg, model, tokens, segments, labels, optimizer, policy)
        )
        print(f"profiled {policy}", flush=True)
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "batch": args.batch,
            "context": args.context,
        },
        "capabilities": capabilities(),
        "kernel_activity": activity,
        "gemm_inventory": gemm_inventory(cfg, args.batch, args.context),
        "config": cfg.to_json(),
        "timestamp_unix": time.time(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
