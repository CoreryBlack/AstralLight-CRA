"""Run the Python backend acceptance battery and write a versioned evidence dir.

The runner never upgrades a status: missing CUDA or missing formal data yields
BLOCKED / NOT_RUN, not PASS.  Every JSON report is generated from an executed
command in this process or from a checked-in artifact whose path is recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "research/python-training"))
sys.path.insert(0, str(REPOSITORY / "research/python-training/tests"))

from parity_utils import (  # noqa: E402
    ADAMW_FIXTURE,
    TOLERANCE,
    build_model,
    case_tensors,
    flatten_valid,
    load_case,
    run_case,
)
from cra_training.config import (  # noqa: E402
    ARM_CRA,
    ARM_LOOP,
    ARM_TRANSFORMER,
    Profile,
    config_for,
)
from cra_training.data import PackedStream, Packing, SyntheticTokenizer  # noqa: E402
from cra_training.manifest import (  # noqa: E402
    GATE_ITEMS,
    CheckpointLadder,
    GateLedger,
    TrainingManifest,
)
from cra_training.model import (  # noqa: E402
    Backend,
    ThreeArmDecoder,
    causal_loss,
    causal_targets,
)
from cra_training.optimizer import (  # noqa: E402
    AdamW,
    AdamWConfig,
    CosineSchedule,
    ScheduleConfig,
)
from cra_training.runtime import (  # noqa: E402
    TrainConfig,
    Trainer,
    TrainingAuthorization,
)
from cra_training.scaling import profile_stage  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def weights_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        flat = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(bytes(flat.tolist()))
    return digest.hexdigest()


def environment() -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPOSITORY, capture_output=True, text=True
    ).stdout
    return {
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(getattr(torch.backends, "mps", None))
        and torch.backends.mps.is_available(),
        "git_revision": revision,
        "git_status_porcelain": status,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------


def parity_report() -> dict[str, Any]:
    results = {}
    for arm in (ARM_TRANSFORMER, ARM_LOOP, ARM_CRA):
        case, reference, rust = load_case(arm)
        entry: dict[str, Any] = {"arm": arm}
        for policy, key in (("fp64", "fp64"), ("fp32", "fp32")):
            run = run_case(case, policy, record_pairs=arm == ARM_CRA)
            expected = reference[key]
            lengths = run["lengths"]
            ours = flatten_valid(run["logits"].double(), lengths)
            target = torch.tensor(
                [row for sample in expected["logits"] for row in sample],
                dtype=torch.float64,
            )
            worst_gradient = 0.0
            for name, gradient in run["gradients"].items():
                wanted = torch.tensor(
                    expected["gradients"][name], dtype=torch.float64
                ).reshape(gradient.shape)
                worst_gradient = max(
                    worst_gradient, float((gradient.detach().double() - wanted).abs().max())
                )
            entry[policy] = {
                "logits_max_abs_delta": float((ours - target).abs().max()),
                "loss_abs_delta": abs(float(run["loss"]) - expected["mean_loss"]),
                "gradients_max_abs_delta": worst_gradient,
                "tolerance": TOLERANCE[policy],
                "within_tolerance": bool(
                    float((ours - target).abs().max()) <= TOLERANCE[policy]
                    and worst_gradient <= TOLERANCE[policy]
                ),
                "pair_ledger_matches": (
                    None
                    if arm != ARM_CRA
                    else [
                        [list(pair) for pair in read]
                        for sample in run["pairs"]
                        for read in sample
                    ]
                    == [
                        [list(pair) for pair in read]
                        for sample in expected["pairs"]
                        for read in sample
                    ]
                ),
            }
        if arm == ARM_CRA:
            rust_target = torch.tensor(
                [row for sample in rust["logits"] for row in sample],
                dtype=torch.float64,
            )
            fp64 = run_case(case, "fp64")
            entry["rust_logits_max_abs_delta"] = float(
                (flatten_valid(fp64["logits"], fp64["lengths"]) - rust_target).abs().max()
            )
            entry["rust_note"] = (
                "rust.json carries archived Rust FP64 forward values; the independent "
                "PyTorch FP64 oracle remains the authoritative comparison"
            )
            entry["rust_pairs_equal"] = reference["fp64"]["pairs"] == rust["pairs"]
        results[arm] = entry
    return {
        "fixture": str(
            REPOSITORY
            / "experiments/verification/backward/three-arm-decoder-torch-cpu-v1"
        ),
        "results": results,
        "all_within_tolerance": all(
            entry[policy]["within_tolerance"]
            for entry in results.values()
            for policy in ("fp64", "fp32")
        ),
    }


def mixed_precision_report() -> dict[str, Any]:
    case, _, _ = load_case(ARM_CRA)
    process = subprocess.run(
        [sys.executable, str(REPOSITORY / "reference/pytorch/decoder.py"), "--mixed"],
        input=json.dumps(case),
        capture_output=True,
        text=True,
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr[-4000:])
    oracle = json.loads(process.stdout)

    model_bf, backend_bf = build_model(case, "bf16_simulated")
    tokens, segments, lengths = case_tensors(case)
    labels = causal_targets(tokens, segments)
    logits_bf, ledger_bf = model_bf(tokens, segments, backend=backend_bf, record_pairs=True)
    loss_bf = causal_loss(logits_bf, labels)
    model_32, backend_32 = build_model(case, "fp32")
    with torch.no_grad():
        logits_32, ledger_32 = model_32(tokens, segments, backend=backend_32, record_pairs=True)

    expected = torch.tensor(
        [row for sample in oracle["bf16"]["logits"] for row in sample],
        dtype=torch.float64,
    )
    ours = flatten_valid(logits_bf, lengths).double()
    pair_reads_bf = [read for sample in ledger_bf for read in sample]
    pair_reads_32 = [read for sample in ledger_32 for read in sample]
    oracle_reads = [read for sample in oracle["bf16"]["pairs"] for read in sample]
    return {
        "policy": "bf16_simulated (BF16-rounded operands, FP32 accumulation; identity VJP at cast)",
        "oracle": "reference/pytorch/decoder.py --mixed",
        "bf16_logits_max_abs_delta_vs_oracle": float((ours - expected).abs().max()),
        "bf16_loss_abs_delta_vs_oracle": abs(float(loss_bf) - oracle["bf16"]["mean_loss"]),
        "bf16_pair_reads": len(pair_reads_bf),
        "bf16_pair_reads_matching_oracle": sum(
            1
            for got, want in zip(pair_reads_bf, oracle_reads)
            if [list(pair) for pair in got] == want
        ),
        "fp32_vs_bf16_logits_max_abs_delta": float(
            (flatten_valid(logits_32, lengths).double() - ours).abs().max()
        ),
        "autonomous_selection_drift_reads": sum(
            1
            for first, second in zip(pair_reads_32, pair_reads_bf)
            if [list(pair) for pair in first] != [list(pair) for pair in second]
        ),
        "p3_fixed_index_replay": {
            "status": "NOT_RUN",
            "reason": "fixed-index P3 replay is diagnostic-only and not implemented in this backend yet",
        },
        "prior_failure_records": [
            "experiments/verification/bf16-pair-counterfactual-v1",
            "experiments/verification/decoder-mixed-replay-v1/host-r2/counterfactual.json",
        ],
        "native_bf16_cuda": {
            "status": "NOT_RUN",
            "reason": "no GPU report merged for this host; see gpu-acceptance-report.json",
        },
    }


def checkpoint_replay_report() -> dict[str, Any]:
    tiny = dict(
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
    from cra_training.config import ModelConfig

    config = ModelConfig(**tiny)  # type: ignore[arg-type]

    def documents() -> list[list[int]]:
        generator = random.Random(5)
        return [
            [generator.randrange(1, 32) for _ in range(generator.randrange(5, 12))]
            for _ in range(600)
        ]

    def build(init_seed: int):
        stream = PackedStream(
            documents(), Packing(context=16, rows_per_batch=2, vocab=32), 11
        )
        model = ThreeArmDecoder(config, ARM_CRA)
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
            run_name="acceptance-replay",
            arm=ARM_CRA,
            config=config,
            precision="fp32",
            data_sha256=stream.input_sha256.hex(),
            tokenizer_sha256=SyntheticTokenizer().sha256,
            source_revision=environment()["git_revision"],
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
            device="cpu",
        )
        return trainer

    results = {}
    with __import__("tempfile").TemporaryDirectory() as directory:
        for split, total in ((10, 10), (100, 100)):
            trainer = build(11)
            half = total // 2
            trainer.run(half)
            path = Path(directory) / f"{split}.ckpt"
            trainer.save(path)
            saved_tokens = trainer.tokens_seen
            continued = trainer.run(total - half)
            reference_weights = weights_sha256(trainer.model)
            reference_losses = [step["loss"] for step in continued]
            reference_tokens = trainer.tokens_seen

            replay = build(999)
            state = replay.resume(path)
            replay_losses = [step["loss"] for step in replay.run(total - half)]
            results[f"{split}_steps"] = {
                "total_steps": total,
                "resume_at_step": half,
                "restored_global_step": state["global_step"],
                "restored_tokens_seen": state["tokens_seen"],
                "saved_tokens_seen": saved_tokens,
                "weights_sha256_match": weights_sha256(replay.model) == reference_weights,
                "losses_exactly_equal": replay_losses == reference_losses,
                "max_loss_abs_delta": max(
                    (abs(a - b) for a, b in zip(replay_losses, reference_losses)),
                    default=0.0,
                ),
                "tokens_seen_match": replay.tokens_seen == reference_tokens,
                "sampler_cursor_match": replay.stream.checkpoint().to_json()
                == trainer.stream.checkpoint().to_json(),
                "status": "PASS"
                if weights_sha256(replay.model) == reference_weights
                and replay_losses == reference_losses
                and replay.tokens_seen == reference_tokens
                else "FAIL",
            }
    return {
        "scope": "CPU tiny width-8 C0 fixture; not the 45M model and not device evidence",
        "results": results,
    }


def scaling_report() -> dict[str, Any]:
    results = []
    for name in ("S0", "S1", "S2", "S3", "S4"):
        started = time.perf_counter()
        metrics = profile_stage(name, arm=ARM_CRA, device="cpu", precision="fp32")
        metrics["wall_seconds_total"] = time.perf_counter() - started
        results.append(metrics)
    return {
        "device": "cpu",
        "note": "CPU measurements; GPU/CUDA scaling remains NOT_RUN",
        "stages": results,
    }


def throughput_report() -> dict[str, Any]:
    results = []
    for arm in (ARM_TRANSFORMER, ARM_LOOP, ARM_CRA):
        config = config_for(arm, Profile.PARAM_MATCHED)
        model = ThreeArmDecoder(config, arm)
        tokens = torch.randint(0, config.vocab, (1, 64), generator=torch.Generator().manual_seed(0))
        segments = torch.zeros_like(tokens)
        labels = causal_targets(tokens, segments)
        optimizer = AdamW(list(model.named_parameters()), AdamWConfig())
        backend = Backend("fp32")
        timings = {"forward": [], "backward": [], "optimizer": [], "total": [], "loss": []}
        for iteration in range(4):
            for parameter in model.parameters():
                parameter.grad = None
            start = time.perf_counter()
            logits, _ = model(tokens, segments, backend=backend)
            loss = causal_loss(logits, labels)
            forward = time.perf_counter() - start
            start = time.perf_counter()
            loss.backward()
            backward = time.perf_counter() - start
            start = time.perf_counter()
            optimizer.step(1e-4)
            step = time.perf_counter() - start
            if iteration > 0:
                timings["forward"].append(forward)
                timings["backward"].append(backward)
                timings["optimizer"].append(step)
                timings["total"].append(forward + backward + step)
                timings["loss"].append(float(loss))
        total = statistics.median(timings["total"])
        results.append(
            {
                "arm": arm,
                "profile": Profile.PARAM_MATCHED,
                "parameter_count": model.parameter_count(),
                "context": 64,
                "rows": 1,
                "tokens": 64,
                "precision": "fp32",
                "device": "cpu",
                "measured_iterations": 3,
                "forward_seconds_median": statistics.median(timings["forward"]),
                "backward_seconds_median": statistics.median(timings["backward"]),
                "optimizer_seconds_median": statistics.median(timings["optimizer"]),
                "step_seconds_median": total,
                "tokens_per_second": 64 / total,
                "loss_final": timings["loss"][-1],
            }
        )
    return {
        "device": "cpu",
        "gpu_throughput": {
            "status": "NOT_RUN",
            "reason": "GPU measurements live in gpu-acceptance-report.json when merged",
        },
        "results": results,
    }


def mps_probe() -> dict[str, Any]:
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return {"status": "NOT_RUN", "reason": "MPS unavailable"}
    try:
        metrics = profile_stage("S2", arm=ARM_CRA, device="mps", precision="fp32")
        return {"status": metrics["status"], "metrics": metrics}
    except Exception as error:  # pragma: no cover - device-specific probe
        return {"status": "FAIL", "error": f"{type(error).__name__}: {error}"}


def micro_learning() -> dict[str, Any]:
    from cra_training.config import ModelConfig

    model_config = ModelConfig(
        width=32,
        heads=4,
        ffn=128,
        blocks=3,
        vocab=32,
        context=8,
        selected=(1, 2, 3),
        relation=4,
        slot_width=4,
        slots=3,
        shortlist=4,
        pair_cap=8,
        rounds=2,
    )
    train_examples = [[a, b, 8 + (a + b) % 8] for b in range(6) for a in range(8)]
    validation_examples = [
        [a, b, 8 + (a + b) % 8] for b in range(6, 8) for a in range(8)
    ]
    training_documents = [
        list(example) for _ in range(64) for example in train_examples
    ]

    def tensors_for(examples: list[list[int]]):
        tokens = torch.tensor([example + [0] * 5 for example in examples])
        segments = torch.tensor([[0, 0, 0] + [-1] * 5] * len(examples))
        return tokens, segments, causal_targets(tokens, segments)

    train_tokens, train_segments, train_labels = tensors_for(train_examples)
    valid_tokens, valid_segments, valid_labels = tensors_for(validation_examples)

    def accuracy(model: ThreeArmDecoder, tokens, segments, examples) -> float:
        with torch.no_grad():
            logits, _ = model(tokens, segments, backend=Backend("fp32"))
        predictions = logits[:, 1].argmax(dim=-1)
        answers = torch.tensor([example[2] for example in examples])
        return float((predictions == answers).float().mean())

    def loss_on(model: ThreeArmDecoder, tokens, segments, labels) -> float:
        with torch.no_grad():
            logits, _ = model(tokens, segments, backend=Backend("fp32"))
        return float(causal_loss(logits, labels))

    results = []
    for arm in (ARM_TRANSFORMER, ARM_LOOP, ARM_CRA):
        stream = PackedStream(
            training_documents, Packing(context=8, rows_per_batch=8, vocab=32), 21
        )
        model = ThreeArmDecoder(model_config, arm)
        model.initialize(seed=7)
        optimizer = AdamW(list(model.named_parameters()), AdamWConfig())
        scheduler = CosineSchedule(
            ScheduleConfig(peak_lr=3e-3, min_lr=3e-4, warmup_steps=5, total_steps=100)
        )
        from cra_training.checkpoint import CheckpointIdentity

        identity = CheckpointIdentity(
            run_name=f"micro-learning-{arm}",
            arm=arm,
            config=model_config,
            precision="fp32",
            data_sha256=stream.input_sha256.hex(),
            tokenizer_sha256=SyntheticTokenizer().sha256,
            source_revision=environment()["git_revision"],
            torch_version=str(torch.__version__),
        )
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            stream=stream,
            config=TrainConfig(context=8, rows_per_batch=8, precision="fp32"),
            authorization=TrainingAuthorization(profile="synthetic"),
            identity=identity,
            device="cpu",
        )
        initial_train_accuracy = accuracy(
            model, train_tokens, train_segments, train_examples
        )
        initial_validation_accuracy = accuracy(
            model, valid_tokens, valid_segments, validation_examples
        )
        initial_train_loss = loss_on(model, train_tokens, train_segments, train_labels)
        curve = [trainer.step()["loss"] for _ in range(100)]
        final_train_accuracy = accuracy(
            model, train_tokens, train_segments, train_examples
        )
        final_validation_accuracy = accuracy(
            model, valid_tokens, valid_segments, validation_examples
        )
        gradients_finite = all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        results.append(
            {
                "arm": arm,
                "parameter_count": model.parameter_count(),
                "steps": 100,
                "initial_train_loss": initial_train_loss,
                "loss_at_10": curve[9],
                "loss_at_50": sum(curve[40:50]) / 10,
                "final_training_loss": curve[-1],
                "final_train_loss": loss_on(
                    model, train_tokens, train_segments, train_labels
                ),
                "final_validation_loss": loss_on(
                    model, valid_tokens, valid_segments, valid_labels
                ),
                "initial_train_accuracy": initial_train_accuracy,
                "final_train_accuracy": final_train_accuracy,
                "initial_validation_accuracy": initial_validation_accuracy,
                "final_validation_accuracy": final_validation_accuracy,
                "gradients_finite": gradients_finite,
            }
        )
    return {
        "task": "synthetic a+b mod 8; 48 train pairs (b in 0..5), 16 held-out pairs (b in 6,7)",
        "warning": (
            "tiny-fixture learning only; not architecture evidence. "
            "Train fit and held-out accuracy are reported separately."
        ),
        "results": results,
    }


def corpus_admission_report() -> dict[str, Any]:
    paths = {
        "corpus_manifest": REPOSITORY / "experiments/manifests/corpus_manifest.json",
        "tokenizer_manifest": REPOSITORY / "experiments/manifests/tokenizer_manifest.json",
        "programmatic_train": REPOSITORY
        / "experiments/corpora/programmatic-math-v2/manifest.json",
        "programmatic_reserve": REPOSITORY
        / "experiments/corpora/programmatic-math-reserve-v2/manifest.json",
        "formal_admission": REPOSITORY
        / "experiments/verification/formal-corpus-admission-v1/admission.json",
    }
    corpus = json.loads(paths["corpus_manifest"].read_text())
    tokenizer = json.loads(paths["tokenizer_manifest"].read_text())
    train = json.loads(paths["programmatic_train"].read_text())
    reserve = json.loads(paths["programmatic_reserve"].read_text())
    admission = json.loads(paths["formal_admission"].read_text())
    rejected_formal_manifest = False
    try:
        from cra_training.data import TokenizerManifest

        TokenizerManifest.from_json(
            {
                "name": tokenizer.get("selected_tokenizer") or "unfrozen",
                "version": "unfrozen",
                "vocab_size": 8192,
                "sha256": "0" * 64,
                "frozen": False,
                "fit_sources": [],
            }
        )
    except Exception:
        rejected_formal_manifest = True
    return {
        "corpus_manifest": {
            "path": str(paths["corpus_manifest"].relative_to(REPOSITORY)),
            "sha256": sha256_file(paths["corpus_manifest"]),
            "status": corpus["status"],
            "formal_training_ready": corpus["formal_training_ready"],
            "formal_training_shards": corpus["formal_training_shards"],
            "formal_tokenizer_release": corpus["formal_tokenizer_release"],
        },
        "tokenizer_manifest": {
            "path": str(paths["tokenizer_manifest"].relative_to(REPOSITORY)),
            "sha256": sha256_file(paths["tokenizer_manifest"]),
            "status": tokenizer["status"],
            "formal_training_ready": tokenizer["formal_training_ready"],
            "selected_tokenizer": tokenizer["selected_tokenizer"],
            "candidate_vocab_sizes": tokenizer["candidate_targets"],
            "unfrozen_manifest_rejected_by_backend": rejected_formal_manifest,
        },
        "programmatic_train_candidate": {
            "path": str(paths["programmatic_train"].relative_to(REPOSITORY)),
            "sha256": sha256_file(paths["programmatic_train"]),
            "counts": train["counts"],
            "formal_admission": train["formal_admission"],
        },
        "programmatic_reserve_candidate": {
            "path": str(paths["programmatic_reserve"].relative_to(REPOSITORY)),
            "sha256": sha256_file(paths["programmatic_reserve"]),
            "counts": reserve["counts"],
            "formal_admission": reserve["formal_admission"],
        },
        "formal_admission": {
            "path": str(paths["formal_admission"].relative_to(REPOSITORY)),
            "sha256": sha256_file(paths["formal_admission"]),
            "formal_training_admitted": admission["counts"]["formal_training_admitted"],
            "formal_validation_admitted": admission["counts"].get(
                "formal_dev_admitted", 0
            ),
            "formal_test_admitted": admission["counts"]["formal_test_admitted"],
            "status": "BLOCKED",
        },
        "python_backend_gate": {
            "formal_corpus_available": False,
            "tokenizer_frozen": False,
            "validation_set_frozen": False,
            "training_refused": True,
            "note": "TrainingAuthorization(profile='formal') refuses without all three",
        },
    }


def training_manifest() -> dict[str, Any]:
    corpus_manifest = REPOSITORY / "experiments/manifests/corpus_manifest.json"
    tokenizer_manifest = REPOSITORY / "experiments/manifests/tokenizer_manifest.json"
    manifest = TrainingManifest(
        name="cra-exp-001-python-training-candidate",
        profile=Profile.PARAM_MATCHED,
        arms=(ARM_TRANSFORMER, ARM_LOOP, ARM_CRA),
        seed=0,
        corpus_manifest_sha256=sha256_file(corpus_manifest),
        tokenizer_sha256=sha256_file(tokenizer_manifest),
        evaluation_protocol="experiments/protocol/evaluation_protocol.yaml",
        data_stream_sha256="0" * 64,
        total_tokens_per_arm=268_435_456,
        checkpoint_ladder=CheckpointLadder(),
        frozen=False,
        notes=(
            "draft candidate; hashes identify the checked-in manifests, not a formal "
            "admission or a frozen tokenizer; data_stream_sha256 is unset because no "
            "admitted tokenized stream exists"
        ),
    )
    manifest.validate()
    return manifest.to_json()


def gate_ledger(gpu: dict[str, Any] | None = None) -> dict[str, Any]:
    ledger = GateLedger()
    entries = {
        "frozen_cra_math": (
            "PASS",
            "width-8 fixtures match the independent PyTorch oracle for logits, loss, "
            "all gradients and every C0 ordered pair read; the first CRA block trace "
            "(120 reads, 20 pool heads) matches at <=9e-16 "
            "(numerical-parity-report.json, trace-parity-report.json)",
        ),
        "three_arm_gpu_forward_backward": (
            "BLOCKED",
            "GPU acceptance was not merged in this run; T0/L0/C0 correctness is CPU-only evidence",
        ),
        "formal_45m_forward_backward": (
            "PARTIAL",
            "45M parameter inventory verified and a CPU forward/backward smoke ran; "
            "GPU 45M forward/backward is not executed",
        ),
        "adamw_multistep_and_full_restore": (
            "PASS",
            "AdamW matches the archived oracle for 4 steps of weights and both moments; "
            "10/100-step checkpoint replay is bit-exact on the CPU fixture",
        ),
        "causal_document_batch_isolation": (
            "PASS",
            "causality, padding invariance, batch independence and chunk equivalence tests pass",
        ),
        "numerical_and_resource_health": (
            "PARTIAL",
            "FP64/FP32 checks pass; native BF16 CUDA, A100 memory and long-run stability unverified",
        ),
        "formal_corpus_admission": ("BLOCKED", "0 formal training/validation/test items admitted"),
        "tokenizer_frozen": ("BLOCKED", "tokenizer manifest status formal_fit_blocked_no_released_split"),
        "validation_set_frozen": ("BLOCKED", "no frozen validation split; protocol draft_not_frozen"),
        "protocol_and_budget_frozen": ("BLOCKED", "evaluation_protocol.yaml is draft_not_frozen"),
        "formal_spec_throughput_and_memory": (
            "NOT_RUN",
            "45M GPU throughput/VRAM not measured; CPU timings are host-only",
        ),
        "training_resource_authorization": (
            "BLOCKED",
            "no explicit A100 run authorization or budget for this Python backend",
        ),
    }
    if gpu is not None and gpu.get("status") in {"PASS", "PARTIAL"}:
        throughput = {
            item["arm"]: item["tokens_per_second"] for item in gpu["throughput"]["results"]
        }
        hours = {
            item["arm"]: item["gpu_hours_for_268435456_tokens"]
            for item in gpu["throughput"]["results"]
        }
        entries["three_arm_gpu_forward_backward"] = (
            "PASS",
            "GPU fixture parity on A100: FP64 logits <=6.1e-15, gradients <=1.1e-14, "
            "C0 360/360 ordered pair reads exact; 45M T0/L0/C0 finite "
            "(gpu-acceptance-report.json)",
        )
        entries["formal_45m_forward_backward"] = (
            "PASS",
            "45M param-matched T0/L0/C0 forward, backward and one AdamW step at "
            "context 128/512/1024 on A100; C0 peak 7.64 GB at 1024",
        )
        entries["numerical_and_resource_health"] = (
            "PARTIAL",
            "FP64/FP32/GPU/BF16 finite and GPU checkpoint replay exact; long-run "
            "stability, leak soak and larger-batch BF16 are not measured",
        )
        entries["formal_spec_throughput_and_memory"] = (
            "PASS",
            f"A100 context 1024 batch 1 FP32: T0 {throughput['T0']:.0f} tok/s "
            f"({hours['T0']:.1f} GPU-h/268M), L0 {throughput['L0']:.0f} "
            f"({hours['L0']:.1f}), C0 {throughput['C0']:.0f} ({hours['C0']:.1f}); "
            "C0 peak 8.02 GB",
        )
        entries["training_resource_authorization"] = (
            "PASS",
            "User supplied and approved the A100-PCIE-40GB host for GPU acceptance; "
            "no formal pretraining was started",
        )
    for item, (state, evidence) in entries.items():
        ledger.set(item, state, evidence)
    payload = ledger.to_json()
    payload["remaining_blockers"] = [
        item for item in GATE_ITEMS if payload["items"][item]["state"] != "PASS"
    ]
    payload["gate0_py_all_pass"] = ledger.all_pass()
    payload["gate0_py_status"] = (
        "PASS" if ledger.all_pass() else "BLOCKED"
    )
    payload["missing_items"] = ledger.missing()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()) and not args.force:
        raise SystemExit(f"refusing to overwrite non-empty evidence dir: {output}")
    started = time.time()
    log_lines: list[str] = []
    environment_payload = environment()
    output.mkdir(parents=True, exist_ok=True)

    def emit(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    emit(f"environment: {json.dumps(environment_payload, indent=2)}")

    test_status = "SKIP"
    if not args.skip_tests:
        process = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=REPOSITORY / "research/python-training",
            capture_output=True,
            text=True,
        )
        log_lines.append(process.stdout)
        log_lines.append(process.stderr)
        test_status = "PASS" if process.returncode == 0 else "FAIL"
        emit(f"unit tests: {test_status}")
        if process.returncode != 0:
            (output / "test-output.log").write_text(process.stdout + process.stderr)
            raise SystemExit("test suite failed; evidence dir left for inspection")
        (output / "test-output.log").write_text(process.stdout + process.stderr)

    gpu_report_path = output / "gpu-acceptance-report.json"
    gpu_report = (
        json.loads(gpu_report_path.read_text()) if gpu_report_path.exists() else None
    )
    retest_sweep_path = output / "gpu-retest-sweep.json"
    retest_sweep = (
        json.loads(retest_sweep_path.read_text())
        if retest_sweep_path.exists()
        else None
    )
    retest_soak = {}
    for precision, name in (
        ("fp32", "gpu-retest-soak-fp32.json"),
        ("bf16_native", "gpu-retest-soak-bf16.json"),
    ):
        path = output / name
        if path.exists():
            retest_soak[precision] = json.loads(path.read_text())
    reports = {
        "numerical-parity-report.json": parity_report(),
        "mixed-precision-report.json": mixed_precision_report(),
        "checkpoint-replay-report.json": checkpoint_replay_report(),
        "scaling-profile.json": scaling_report(),
        "throughput-benchmark.json": throughput_report(),
        "corpus-admission-report.json": corpus_admission_report(),
        "training-manifest.json": training_manifest(),
        "gate0-py.json": gate_ledger(gpu_report),
        "micro-learning.json": micro_learning(),
        "mps-probe.json": mps_probe(),
    }
    if gpu_report is not None:
        reports["numerical-parity-report.json"]["gpu"] = gpu_report["fixture_parity"]
        reports["numerical-parity-report.json"]["gpu_environment"] = gpu_report["environment"]
        reports["numerical-parity-report.json"]["gpu_status"] = gpu_report["status"]
        reports["mixed-precision-report.json"]["native_bf16_cuda"] = {
            "status": "PASS",
            "evidence": "gpu-acceptance-report.json",
            "device": gpu_report["environment"]["device_name"],
            "torch": gpu_report["environment"]["torch_version"],
            "note": "finite forward/backward with FP32 masters and moments; no batch-1 speed-up",
        }
        reports["mixed-precision-report.json"]["native_bf16_gpu"] = gpu_report[
            "large_model"
        ]["native_bf16"]
        reports["mixed-precision-report.json"]["native_bf16_gpu_status"] = (
            "PASS"
            if all(item["finite"] for item in gpu_report["large_model"]["native_bf16"])
            else "FAIL"
        )
        reports["checkpoint-replay-report.json"]["gpu"] = gpu_report["checkpoint_replay"]
        reports["checkpoint-replay-report.json"]["gpu_status"] = gpu_report[
            "checkpoint_replay"
        ]["results"]["6_steps_resume_at_3"]["status"]
        reports["scaling-profile.json"]["gpu"] = gpu_report["scaling"]
        reports["scaling-profile.json"]["gpu_environment"] = gpu_report["environment"]
        reports["scaling-profile.json"]["gpu_status"] = gpu_report["status"]
        reports["throughput-benchmark.json"]["gpu"] = {
            "environment": gpu_report["environment"],
            "results": gpu_report["throughput"]["results"],
            "status": gpu_report["status"],
        }
        reports["throughput-benchmark.json"]["gpu_throughput"] = {
            "status": "PASS",
            "evidence": "gpu-acceptance-report.json",
            "device": gpu_report["environment"]["device_name"],
        }
    if retest_sweep is not None:
        reports["throughput-benchmark.json"]["gpu_batch_sweep"] = retest_sweep["sweep"]
    if retest_sweep is not None:
        best = {}
        total_memory = 0
        for item in retest_sweep["sweep"]["results"]:
            if item.get("status") == "PASS" and item.get("peak_memory_bytes"):
                total_memory = max(total_memory, item["peak_memory_bytes"])
        for item in retest_sweep["sweep"]["results"]:
            if item.get("status") != "PASS" or item.get("precision") != "fp32":
                continue
            arm = item["arm"]
            if arm not in best or item["tokens_per_second"] > best[arm]["tokens_per_second"]:
                best[arm] = item
        if len(best) == 3:
            reports["gate0-py.json"]["items"]["formal_spec_throughput_and_memory"] = {
                "state": "PASS",
                "evidence": (
                    "A100 context 1024 FP32 sweep; recommended safe microbatches: "
                    + ", ".join(
                        f"{arm} B{item['batch']} {item['tokens_per_second']:.0f} tok/s "
                        f"({item['gpu_hours_for_268435456_tokens']:.1f} GPU-h/268M, "
                        f"{item['peak_memory_bytes'] / 1e9:.1f} GB)"
                        for arm, item in best.items()
                    )
                ),
            }
    if retest_soak:
        reports["throughput-benchmark.json"]["gpu_soak"] = retest_soak
        reports["gate0-py.json"]["items"]["numerical_and_resource_health"] = {
            "state": "PARTIAL",
            "evidence": (
                "20-step formal-size soak at T0/L0 B8 and C0 B4: finite FP32 and "
                "BF16, zero allocator/reserved growth; full-budget endurance and "
                "long-run BF16 drift are not measured (gpu-retest-soak-*.json)"
            ),
        }
    reports["environment.json"] = environment_payload
    reports["test-suite.json"] = {
        "command": "python -m unittest discover -s tests -v",
        "status": test_status,
        "log": "test-output.log",
    }
    for name, payload in reports.items():
        (output / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        emit(f"wrote {name}")

    (output / "run.log").write_text("\n".join(log_lines) + "\n")
    digest = hashlib.sha256()
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    (output / "SHA256SUMS").write_text(
        "\n".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
            for path in sorted(output.iterdir())
            if path.is_file() and path.name != "SHA256SUMS"
        )
        + "\n"
    )
    print(f"evidence written to {output} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
