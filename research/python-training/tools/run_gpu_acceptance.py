"""Execute the Python backend acceptance battery on a CUDA device.

This script is uploaded to the authorized A100 host and run there.  It never
starts formal pretraining; it only measures correctness, memory and throughput
for the already-verified CPU backend.  Results are written as JSON so they can
be copied back into the versioned evidence directory.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Set before importing torch: required for deterministic cuBLAS reductions.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from cra_training.config import (
    ARM_CRA,
    ARM_LOOP,
    ARM_TRANSFORMER,
    ARMS,
    Profile,
    ModelConfig,
    config_for,
)
from cra_training.data import PackedStream, Packing
from cra_training.model import (
    Backend,
    ThreeArmDecoder,
    causal_loss,
    causal_targets,
)
from cra_training.optimizer import AdamW, AdamWConfig, CosineSchedule, ScheduleConfig
from cra_training.runtime import TrainConfig, Trainer, TrainingAuthorization
from cra_training.scaling import profile_stage

DEVICE = torch.device("cuda")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def synchronize() -> None:
    torch.cuda.synchronize()


def load_case(root: Path, arm: str) -> tuple[dict, dict, dict]:
    case = json.loads((root / f"{arm}.input.json").read_text())
    reference = json.loads((root / f"{arm}.torch.json").read_text())
    rust = json.loads((root / f"{arm}.rust.json").read_text())
    return case, reference, rust


def case_tensors(case: dict):
    lengths = [len(sample) for sample in case["batch"]]
    width = max(lengths)
    tokens = torch.tensor(
        [
            [row["token"] if row is not None else 0 for row in sample]
            + [0] * (width - len(sample))
            for sample in case["batch"]
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    segments = torch.tensor(
        [
            [row["segment"] if row is not None else -1 for row in sample]
            + [-1] * (width - len(sample))
            for sample in case["batch"]
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    return tokens, segments, labels, lengths


def flatten_valid(logits: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    return torch.cat(
        [logits[sample, :length] for sample, length in enumerate(lengths)], dim=0
    )


def build_model(case: dict, policy: str) -> tuple[ThreeArmDecoder, Backend]:
    backend = Backend(policy)
    config = ModelConfig.from_json(case["config"])
    model = ThreeArmDecoder(config, case["arm"]).to(device=DEVICE, dtype=backend.dtype)
    state = {
        name: torch.tensor(
            spec["values"], dtype=backend.dtype, device=DEVICE
        ).reshape(spec["shape"])
        for name, spec in case["leaves"].items()
    }
    model.load_state_dict(state, strict=True)
    return model, backend


def ledger_matches(got: list[list[Any]], expected: list[list[Any]]) -> tuple[int, int]:
    """Return (matching reads, total reads)."""

    matching = 0
    total = 0
    for sample_got, sample_expected in zip(got, expected):
        for read_got, read_expected in zip(sample_got, sample_expected):
            total += 1
            if [list(pair) for pair in read_got] == read_expected:
                matching += 1
    return matching, total


def environment() -> dict[str, Any]:
    import subprocess

    properties = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        driver = "unknown"
    return {
        "driver_version": driver,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": str(torch.backends.cudnn.version()),
        "device_name": properties.name,
        "total_memory_bytes": int(properties.total_memory),
        "capability": [properties.major, properties.minor],
        "multi_processor_count": properties.multi_processor_count,
        "hostname": os.uname().nodename if hasattr(os, "uname") else "unknown",
        "python_version": sys.version.split()[0],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def weights_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        flat = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(bytes(flat.tolist()))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# fixture parity
# ---------------------------------------------------------------------------


def fixture_parity(root: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for arm in ARMS:
        case, reference, rust = load_case(root, arm)
        arm_result: dict[str, Any] = {"arm": arm}
        for policy, key in (("fp64", "fp64"), ("fp32", "fp32")):
            model, backend = build_model(case, policy)
            tokens, segments, labels, lengths = case_tensors(case)
            logits, ledger = model(
                tokens,
                segments,
                backend=backend,
                record_pairs=arm == ARM_CRA,
            )
            loss = causal_loss(logits, labels)
            gradients = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
            named = {
                name: (gradient if gradient is not None else torch.zeros_like(parameter))
                for (name, parameter), gradient in zip(model.named_parameters(), gradients)
            }
            expected = reference[key]
            ours = flatten_valid(logits.detach().cpu().double(), lengths)
            target = torch.tensor(
                [row for sample in expected["logits"] for row in sample],
                dtype=torch.float64,
            )
            worst_gradient = 0.0
            for name, gradient in named.items():
                wanted = torch.tensor(
                    expected["gradients"][name], dtype=torch.float64
                ).reshape(gradient.shape)
                worst_gradient = max(
                    worst_gradient,
                    float((gradient.detach().cpu().double() - wanted).abs().max()),
                )
            entry = {
                "logits_max_abs_delta": float((ours - target).abs().max()),
                "loss_abs_delta": abs(float(loss.detach().cpu()) - expected["mean_loss"]),
                "gradients_max_abs_delta": worst_gradient,
            }
            if arm == ARM_CRA:
                matching, total = ledger_matches(ledger, expected["pairs"])
                entry["pair_reads_matching"] = matching
                entry["pair_reads_total"] = total
                entry["pair_reads_exact"] = matching == total
            if policy == "fp64":
                rust_target = torch.tensor(
                    [row for sample in rust["logits"] for row in sample],
                    dtype=torch.float64,
                )
                entry["rust_logits_max_abs_delta"] = float(
                    (ours - rust_target).abs().max()
                )
            arm_result[policy] = entry
        results[arm] = arm_result
    return results


# ---------------------------------------------------------------------------
# large-model steps
# ---------------------------------------------------------------------------


def big_step(
    arm: str,
    context: int,
    *,
    precision: str = "fp32",
    autocast_bf16: bool = False,
    measure: bool = True,
    optimizer_step: bool = True,
) -> dict[str, Any]:
    config = config_for(arm, Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(config, arm).to(DEVICE)
    optimizer = AdamW(list(model.named_parameters()), AdamWConfig())
    tokens = torch.randint(
        0, config.vocab, (1, context), device=DEVICE
    )
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    backend = Backend(precision)
    context_manager = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if autocast_bf16
        else contextlib.nullcontext()
    )
    torch.cuda.reset_peak_memory_stats()
    synchronize()
    start = time.perf_counter()
    with context_manager:
        logits, _ = model(tokens, segments, backend=backend)
        loss = causal_loss(logits, labels)
    synchronize()
    forward_seconds = time.perf_counter() - start
    start = time.perf_counter()
    loss.backward()
    synchronize()
    backward_seconds = time.perf_counter() - start
    start = time.perf_counter()
    if optimizer_step:
        optimizer.step(1e-4)
    synchronize()
    optimizer_seconds = time.perf_counter() - start
    result = {
        "arm": arm,
        "context": context,
        "rows": 1,
        "tokens": context,
        "parameter_count": model.parameter_count(),
        "precision": "bf16_autocast" if autocast_bf16 else precision,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "optimizer_seconds": optimizer_seconds,
        "step_seconds": forward_seconds + backward_seconds + optimizer_seconds,
        "tokens_per_second": context
        / max(forward_seconds + backward_seconds + optimizer_seconds, 1e-9),
        "loss": float(loss.detach().cpu()),
        "gradient_norm": float(optimizer.last_grad_norm) if optimizer_step else None,
        "finite": bool(
            torch.isfinite(logits).all() and torch.isfinite(loss)
        ),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    }
    if not measure:
        result.pop("tokens_per_second", None)
    return result


def large_model_checks() -> dict[str, Any]:
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    forward_backward = []
    for arm in ARMS:
        for context in (128, 512, 1024):
            forward_backward.append(big_step(arm, context))
    bf16 = []
    for arm in ARMS:
        for context in (512, 1024):
            baseline = big_step(
                arm, context, autocast_bf16=False, optimizer_step=False
            )
            result = big_step(
                arm, context, autocast_bf16=True, optimizer_step=True
            )
            result["fp32_reference_loss"] = baseline["loss"]
            result["loss_abs_delta_vs_fp32"] = abs(result["loss"] - baseline["loss"])
            bf16.append(result)
    return {"fp32": forward_backward, "native_bf16": bf16}


# ---------------------------------------------------------------------------
# scaling ladder
# ---------------------------------------------------------------------------


def scaling() -> dict[str, Any]:
    torch.use_deterministic_algorithms(False)
    stages = []
    for name in ("S0", "S1", "S2", "S3", "S4"):
        stages.append(
            profile_stage(name, arm=ARM_CRA, device="cuda", precision="fp32")
        )
    return {"device": "cuda", "stages": stages}


# ---------------------------------------------------------------------------
# throughput
# ---------------------------------------------------------------------------


def throughput() -> dict[str, Any]:
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = []
    for arm in ARMS:
        config = config_for(arm, Profile.PARAM_MATCHED)
        model = ThreeArmDecoder(config, arm).to(DEVICE)
        optimizer = AdamW(list(model.named_parameters()), AdamWConfig())
        tokens = torch.randint(0, config.vocab, (1, 1024), device=DEVICE)
        segments = torch.zeros_like(tokens)
        labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
        backend = Backend("fp32")
        timings: dict[str, list[float]] = {
            "forward": [],
            "backward": [],
            "optimizer": [],
            "total": [],
        }
        losses = []
        torch.cuda.reset_peak_memory_stats()
        for iteration in range(4):
            for parameter in model.parameters():
                parameter.grad = None
            synchronize()
            start = time.perf_counter()
            logits, _ = model(tokens, segments, backend=backend)
            loss = causal_loss(logits, labels)
            synchronize()
            forward = time.perf_counter() - start
            start = time.perf_counter()
            loss.backward()
            synchronize()
            backward = time.perf_counter() - start
            start = time.perf_counter()
            optimizer.step(1e-4)
            synchronize()
            step = time.perf_counter() - start
            if iteration > 0:
                timings["forward"].append(forward)
                timings["backward"].append(backward)
                timings["optimizer"].append(step)
                timings["total"].append(forward + backward + step)
                losses.append(float(loss.detach().cpu()))
        total = statistics.median(timings["total"])
        results.append(
            {
                "arm": arm,
                "parameter_count": model.parameter_count(),
                "context": 1024,
                "rows": 1,
                "tokens": 1024,
                "precision": "fp32",
                "device": "A100-PCIE-40GB",
                "measured_iterations": 3,
                "forward_seconds_median": statistics.median(timings["forward"]),
                "backward_seconds_median": statistics.median(timings["backward"]),
                "optimizer_seconds_median": statistics.median(timings["optimizer"]),
                "step_seconds_median": total,
                "tokens_per_second": 1024 / total,
                "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "loss_final": losses[-1],
                "gpu_hours_for_268435456_tokens": 268_435_456
                / (1024 / total)
                / 3600.0,
            }
        )
    return {"device": "cuda", "results": results}


# ---------------------------------------------------------------------------
# checkpoint replay
# ---------------------------------------------------------------------------


def checkpoint_replay() -> dict[str, Any]:
    torch.use_deterministic_algorithms(True, warn_only=True)
    tiny = ModelConfig(
        width=8,
        heads=2,
        ffn=16,
        blocks=3,
        vocab=32,
        context=16,
        selected=(1, 2, 3),
        relation=3,
        slot_width=4,
        slots=3,
        shortlist=3,
        pair_cap=4,
        rounds=2,
    )

    def documents() -> list[list[int]]:
        import random

        generator = random.Random(5)
        return [
            [generator.randrange(1, 32) for _ in range(generator.randrange(5, 12))]
            for _ in range(600)
        ]

    def build(init_seed: int):
        stream = PackedStream(
            documents(), Packing(context=16, rows_per_batch=2, vocab=32), 11
        )
        model = ThreeArmDecoder(tiny, ARM_CRA)
        model.initialize(seed=init_seed)
        optimizer = AdamW(
            list(model.named_parameters()),
            AdamWConfig(beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.1, max_grad_norm=1.0),
        )
        scheduler = CosineSchedule(
            ScheduleConfig(peak_lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=200)
        )
        from cra_training.checkpoint import CheckpointIdentity

        identity = CheckpointIdentity(
            run_name="gpu-replay",
            arm=ARM_CRA,
            config=tiny,
            precision="fp32",
            data_sha256=stream.input_sha256.hex(),
            tokenizer_sha256=hashlib.sha256(b"synthetic").hexdigest(),
            source_revision="gpu-acceptance",
            torch_version=str(torch.__version__),
        )
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            stream=stream,
            config=TrainConfig(context=16, rows_per_batch=2, precision="fp32"),
            authorization=TrainingAuthorization(profile="synthetic"),
            identity=identity,
            device="cuda",
        )
        return trainer

    results = {}
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        trainer = build(11)
        trainer.run(3)
        path = Path(directory) / "step3.ckpt"
        trainer.save(path)
        saved_tokens = trainer.tokens_seen
        continued = trainer.run(3)
        reference_weights = weights_sha256(trainer.model)
        reference_losses = [step["loss"] for step in continued]
        reference_tokens = trainer.tokens_seen
        replay = build(999)
        state = replay.resume(path)
        replayed = replay.run(3)
        replayed_losses = [step["loss"] for step in replayed]
        weight_match = weights_sha256(replay.model) == reference_weights
        loss_match = replayed_losses == reference_losses
        results["6_steps_resume_at_3"] = {
            "restored_global_step": state["global_step"],
            "restored_tokens_seen": state["tokens_seen"],
            "saved_tokens_seen": saved_tokens,
            "weights_sha256_match": weight_match,
            "losses_exactly_equal": loss_match,
            "max_loss_abs_delta": max(
                (abs(a - b) for a, b in zip(replayed_losses, reference_losses)),
                default=0.0,
            ),
            "tokens_seen_match": replay.tokens_seen == reference_tokens,
            "sampler_cursor_match": replay.stream.checkpoint().to_json()
            == trainer.stream.checkpoint().to_json(),
            "status": "PASS" if weight_match and loss_match else "FAIL",
        }
    return {
        "scope": "CUDA tiny width-8 C0 fixture, deterministic-warning mode",
        "results": results,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    started = time.time()
    report: dict[str, Any] = {
        "environment": environment(),
        "fixture_parity": fixture_parity(args.fixtures),
        "large_model": large_model_checks(),
        "scaling": scaling(),
        "throughput": throughput(),
        "checkpoint_replay": checkpoint_replay(),
    }
    report["wall_seconds"] = time.time() - started
    critical = {
        "fixture_fp64_logits": all(
            entry["fp64"]["logits_max_abs_delta"] <= 1e-9
            for entry in report["fixture_parity"].values()
        ),
        "fixture_fp64_gradients": all(
            entry["fp64"]["gradients_max_abs_delta"] <= 1e-7
            for entry in report["fixture_parity"].values()
        ),
        "fixture_c0_pairs_exact_fp64": report["fixture_parity"][ARM_CRA]["fp64"][
            "pair_reads_exact"
        ],
        "large_model_finite": all(
            entry["finite"] for entry in report["large_model"]["fp32"]
        ),
        "bf16_finite": all(
            entry["finite"] for entry in report["large_model"]["native_bf16"]
        ),
        "scaling_all_pass": all(
            stage["status"] == "PASS" for stage in report["scaling"]["stages"]
        ),
        "throughput_measured": len(report["throughput"]["results"]) == 3,
        "checkpoint_replay_pass": report["checkpoint_replay"]["results"][
            "6_steps_resume_at_3"
        ]["status"]
        == "PASS",
    }
    report["critical_checks"] = critical
    report["status"] = "PASS" if all(critical.values()) else "PARTIAL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": report["status"], "critical": critical}, indent=2))


if __name__ == "__main__":
    main()
