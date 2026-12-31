#!/usr/bin/env python3
"""Reproducible fixture generator for ``crates/cra-general``.

The Rust tests never execute Python; this tool only (re)generates the committed
JSON fixtures and the fixture manifest from their Python/torch sources:

* ``forward.json``/``gradients.json``/``lm.json``/``adamw.json``/``erf_table.json``
  come from ``research/general-cra/tools/export_rust_fixtures.py`` (torch 2.8,
  f64). The AdamW scenarios are the design-pinned ones: ``betas = (0.9, 0.95)``,
  step 2 has an all-zero gradient (norm 0, unit clipping), step 3 has a global
  norm of exactly 16.4 (clipping exercised).
* ``lm_init.json`` comes from the independent Python implementation of the
  documented initialization scheme (FNV-1a-64 name seed XOR user seed, SplitMix64
  stream, ``U(-bound, bound)``), for
  ``LmConfig(7, 3, 2, 2, 6)`` and ``seed = 0``.
* ``manifest.json`` maps every case to its file, model, configuration, causal
  flag, node aliases, and expectation, and pins every file's SHA-256.

Usage::

    <torch-python> crates/cra-general/tools/generate_fixtures.py [--check]

``--check`` regenerates into a temporary directory twice, requires the two
generations to be byte-identical, and requires every byte to match the
committed fixtures and manifest. A mismatch exits non-zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

MASK64 = (1 << 64) - 1

# Same fixture set and order the Rust tests use.
FIXTURE_FILES = [
    "forward.json",
    "gradients.json",
    "lm.json",
    "adamw.json",
    "erf_table.json",
    "lm_init.json",
    "training_calibration.json",
    "manifest.json",
]

LM_INIT_CONFIG = {
    "vocab_size": 7,
    "width": 3,
    "slots": 2,
    "pair_cap": 2,
    "max_tokens": 6,
}
LM_INIT_SEED = 0

# Design-pinned AdamW oracle scenarios: beta = (0.9, 0.95), step 2 has an
# all-zero gradient (norm 0, unit clipping), step 3 has a global norm of exactly
# 16.4 (clipping exercised).
ADAMW_CONFIG = {
    "beta1": 0.9,
    "beta2": 0.95,
    "epsilon": 1e-8,
    "weight_decay": 0.1,
    "max_grad_norm": 0.5,
}
ADAMW_PARAMETERS = {
    "a": {"shape": [4], "values": [0.25, -0.4, 0.15, 0.3], "decay": True},
    "b": {"shape": [2], "values": [-0.35, 0.4], "decay": False},
    "c": {"shape": [3], "values": [0.05, -0.2, 0.35], "decay": True},
}
ADAMW_UPDATES = [
    {
        "lr": 0.01,
        "gradients": {
            "a": [0.5, -1.0, 0.75, 2.0],
            "b": [-0.25, 1.5],
            "c": [1.0, -2.5, 0.5],
        },
    },
    {
        "lr": 0.01,
        "gradients": {
            "a": [0.0, 0.0, 0.0, 0.0],
            "b": [0.0, 0.0],
            "c": [0.0, 0.0, 0.0],
        },
    },
    {
        "lr": 0.02,
        "gradients": {
            "a": [16.4, 0.0, 0.0, 0.0],
            "b": [0.0, 0.0],
            "c": [0.0, 0.0, 0.0],
        },
    },
    {
        "lr": 0.05,
        "gradients": {
            "a": [-0.25, 1.0, -0.5, 0.5],
            "b": [0.75, -0.25],
            "c": [-0.5, 1.0, -0.75],
        },
    },
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def fnv1a64(name: str) -> int:
    value = 0xCBF29CE484222325
    for byte in name.encode("utf-8"):
        value ^= byte
        value = (value * 0x100000001B3) & MASK64
    return value


class SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
        return value ^ (value >> 31)

    def uniform(self, bound: float) -> float:
        unit = (self.next_u64() >> 11) * (2.0**-53)
        return (2.0 * unit - 1.0) * bound


def core_shapes(d: int, w: int, s: int) -> list[tuple[str, list[int]]]:
    return [
        ("init_target.weight", [w, d]),
        ("init_target.bias", [w]),
        ("slot_ids", [s, w]),
        ("address.weight", [w, d]),
        ("content.weight", [w, d]),
        ("position_query_x.weight", [w, d]),
        ("position_query_state.weight", [w, w]),
        ("pair_query_x.weight", [w, d]),
        ("pair_query_state.weight", [w, w]),
        ("pair_left_address.weight", [w, w]),
        ("pair_right_address.weight", [w, w]),
        ("pair_left_role", [w]),
        ("pair_right_role", [w]),
        ("pair_value.0.weight", [w, 2 * w]),
        ("pair_value.0.bias", [w]),
        ("pair_value.2.weight", [w, w]),
        ("pair_value.2.bias", [w]),
        ("read_gate.weight", [1, d + w]),
        ("read_gate.bias", [1]),
        ("write_gate.weight", [w, d + 2 * w]),
        ("write_gate.bias", [w]),
        ("write_delta.weight", [w, w]),
        ("pool_query.weight", [w, d]),
        ("pool_state.weight", [w, w]),
        ("read_payload.weight", [w, w]),
        ("state_payload.weight", [w, w]),
        ("output.weight", [d, w]),
    ]


def lm_shapes(config: dict) -> list[tuple[str, list[int]]]:
    w = config["width"]
    shapes = [
        (f"core.{name}", shape)
        for name, shape in core_shapes(w, w, config["slots"])
    ]
    shapes.extend(
        [
            ("token_embedding.weight", [config["vocab_size"], w]),
            ("position_embedding.weight", [config["max_tokens"], w]),
            ("lm_head.weight", [config["vocab_size"], w]),
            ("lm_head.bias", [config["vocab_size"]]),
        ]
    )
    return shapes


def core_bound(name: str, d: int, w: int) -> float:
    table = {
        "init_target.weight": 1.0 / math.sqrt(d),
        "init_target.bias": 1.0 / math.sqrt(d),
        "address.weight": 1.0 / math.sqrt(d),
        "content.weight": 1.0 / math.sqrt(d),
        "position_query_x.weight": 1.0 / math.sqrt(d),
        "pair_query_x.weight": 1.0 / math.sqrt(d),
        "pool_query.weight": 1.0 / math.sqrt(d),
        "position_query_state.weight": 1.0 / math.sqrt(w),
        "pair_query_state.weight": 1.0 / math.sqrt(w),
        "pair_left_address.weight": 1.0 / math.sqrt(w),
        "pair_right_address.weight": 1.0 / math.sqrt(w),
        "write_delta.weight": 1.0 / math.sqrt(w),
        "pool_state.weight": 1.0 / math.sqrt(w),
        "read_payload.weight": 1.0 / math.sqrt(w),
        "state_payload.weight": 1.0 / math.sqrt(w),
        "pair_value.2.weight": 1.0 / math.sqrt(w),
        "pair_value.2.bias": 1.0 / math.sqrt(w),
        "pair_value.0.weight": 1.0 / math.sqrt(2 * w),
        "pair_value.0.bias": 1.0 / math.sqrt(2 * w),
        "read_gate.weight": 1.0 / math.sqrt(d + w),
        "read_gate.bias": 1.0 / math.sqrt(d + w),
        "write_gate.weight": 1.0 / math.sqrt(d + 2 * w),
        "write_gate.bias": 1.0 / math.sqrt(d + 2 * w),
        "slot_ids": 0.02,
        "pair_left_role": 0.02,
        "pair_right_role": 0.02,
        "output.weight": 1e-3 / math.sqrt(w),
    }
    return table[name]


def lm_bound(name: str, d: int, w: int) -> float:
    if name in ("token_embedding.weight", "position_embedding.weight"):
        return 0.04
    if name in ("lm_head.weight", "lm_head.bias"):
        return 1.0 / math.sqrt(w)
    return core_bound(name.removeprefix("core."), d, w)


def init_tensor(seed_name: str, shape: list[int], seed: int, bound: float) -> list[float]:
    rng = SplitMix64(fnv1a64(seed_name) ^ seed)
    count = math.prod(shape)
    return [rng.uniform(bound) for _ in range(count)]


def float_leaves(value):
    if isinstance(value, list):
        return [float_leaves(item) for item in value]
    number = float(value)
    if math.isnan(number):
        return "NaN"
    if number == math.inf:
        return "Infinity"
    if number == -math.inf:
        return "-Infinity"
    return number


def lm_init_fixture() -> dict:
    config = LM_INIT_CONFIG
    d = config["width"]
    w = config["width"]
    tensors = {}
    for name, shape in lm_shapes(config):
        seed_name = name.removeprefix("core.")
        values = init_tensor(seed_name, shape, LM_INIT_SEED, lm_bound(name, d, w))
        tensors[name] = {"shape": shape, "data": float_leaves(values)}
    return {
        "format": "cra-general-lm-init-v1",
        "encoding": "f64-sentinel-v1",
        "dtype": "f64",
        "config": config,
        "seed": LM_INIT_SEED,
        "tensors": dict(sorted(tensors.items())),
    }


def node_aliases(case: dict) -> dict[str, str]:
    """Exported node name -> Rust lookup name."""
    if case.get("model") == "core":
        return {name: f"core.{name}" for name in sorted(case.get("nodes") or {})}
    return {name: name for name in sorted(case.get("nodes") or {})}


def manifest(files: dict[str, bytes], payloads: dict[str, dict]) -> dict:
    cases = []
    for file_name in ("forward.json", "gradients.json", "lm.json"):
        for case in payloads[file_name]["cases"]:
            cases.append(
                {
                    "case": case["case"],
                    "file": file_name,
                    "model": case["model"],
                    "config": case["config"],
                    "causal": case["causal"],
                    "node_aliases": node_aliases(case),
                    "expect": case.get("expect"),
                }
            )
    by_file = {}
    for name in FIXTURE_FILES:
        if name == "manifest.json":
            continue
        payload = payloads[name]
        entry = {
            "sha256": hashlib.sha256(files[name]).hexdigest(),
            "bytes": len(files[name]),
        }
        if "cases" in payload:
            entry["case_count"] = len(payload["cases"])
        elif isinstance(payload.get("steps"), list):
            entry["step_count"] = len(payload["steps"])
        elif payload.get("format") == "cra-general-training-calibration-v1":
            entry["steps"] = payload["steps"]
            entry["marks"] = ["initial", "step50", "step100"]
        elif "points" in payload:
            entry["points"] = payload["points"]
        elif "tensors" in payload:
            entry["tensor_count"] = len(payload["tensors"])
        by_file[name] = entry
    return {
        "format": "cra-general-fixture-manifest-v1",
        "encoding": "f64-sentinel-v1",
        "dtype": "f64",
        "files": by_file,
        "cases": cases,
    }


def dump(payload: dict) -> bytes:
    text = json.dumps(payload, allow_nan=False, indent=1, sort_keys=False)
    json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    return (text + "\n").encode("utf-8")


def adamw_fixture(root: Path) -> dict:
    oracle = root / "reference/pytorch/optimizer.py"
    if not oracle.is_file():
        raise SystemExit(f"missing AdamW oracle {oracle}")
    request = {
        "config": ADAMW_CONFIG,
        "parameters": ADAMW_PARAMETERS,
        "updates": ADAMW_UPDATES,
    }
    completed = subprocess.run(
        [sys.executable, str(oracle)],
        input=json.dumps(request, allow_nan=False),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(
            "AdamW oracle failed\nstdout:\n%s\nstderr:\n%s"
            % (completed.stdout, completed.stderr)
        )
    oracle_payload = json.loads(completed.stdout)
    if len(oracle_payload["steps"]) != len(ADAMW_UPDATES):
        raise SystemExit("AdamW oracle step count mismatch")
    return {
        "format": "cra-general-adamw-fixture-v1",
        "encoding": "f64-sentinel-v1",
        "dtype": "f64",
        "torch_version": str(oracle_payload["torch_version"]),
        "config": ADAMW_CONFIG,
        "parameters": ADAMW_PARAMETERS,
        "updates": ADAMW_UPDATES,
        "steps": oracle_payload["steps"],
    }


def training_calibration_fixture(root: Path) -> dict:
    """Run the Python/torch reference training and record its calibration."""
    import torch

    sys.path.insert(0, str(root / "research/general-cra"))
    from cra_general.lm import GeneralCRAReferenceLM

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = {
        "vocab_size": 16,
        "width": 8,
        "slots": 1,
        "pair_cap": 2,
        "max_tokens": 16,
    }
    seed = 0
    model = GeneralCRAReferenceLM(
        config["vocab_size"],
        config["width"],
        config["slots"],
        config["pair_cap"],
        config["max_tokens"],
    ).double()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            base = name.removeprefix("core.")
            values = init_tensor(
                base,
                list(parameter.shape),
                seed,
                lm_bound(name, config["width"], config["width"]),
            )
            parameter.copy_(
                torch.tensor(values, dtype=torch.float64).reshape(parameter.shape)
            )

    def sequence(start: int) -> list[int]:
        return [(start + 5 * position) % config["vocab_size"] for position in range(config["max_tokens"])]

    train = torch.tensor([sequence(start) for start in range(12)], dtype=torch.long)
    held = torch.tensor([sequence(start) for start in range(12, 16)], dtype=torch.long)
    parameters = [parameter for _, parameter in model.named_parameters()]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=0.05,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        fused=False,
        foreach=False,
    )

    marks = {0, 50, 100}
    records = {}
    for step in range(101):
        optimizer.zero_grad()
        loss = model.next_token_loss(train)
        if step in marks:
            with torch.no_grad():
                held_loss = model.next_token_loss(held)
            records[step] = {"train": loss.item(), "held": held_loss.item()}
        if step == 100:
            break
        loss.backward()
        norm = math.sqrt(
            sum(float(gradient.double().pow(2).sum()) for gradient in (p.grad for p in parameters))
        )
        scale = min(1.0, 1.0 / norm) if norm else 1.0
        with torch.no_grad():
            for parameter in parameters:
                parameter.grad.mul_(scale)
        optimizer.step()

    return {
        "format": "cra-general-training-calibration-v1",
        "encoding": "f64-sentinel-v1",
        "dtype": "f64",
        "torch_version": str(torch.__version__),
        "config": config,
        "seed": seed,
        "optimizer": {
            "lr": 0.05,
            "beta1": 0.9,
            "beta2": 0.95,
            "epsilon": 1e-8,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
        },
        "steps": 100,
        "initial": records[0],
        "step50": records[50],
        "step100": records[100],
    }


def generate_torch_fixtures(out_dir: Path) -> dict[str, dict]:
    root = repo_root()
    exporter = root / "research/general-cra/tools/export_rust_fixtures.py"
    if not exporter.is_file():
        raise SystemExit(f"missing exporter {exporter}")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "research/general-cra")
    subprocess.run(
        [
            sys.executable,
            str(exporter),
            "--out",
            str(out_dir),
            "--with-erf",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    payloads = {}
    for name in ("forward.json", "gradients.json", "lm.json", "erf_table.json"):
        payloads[name] = json.loads((out_dir / name).read_text(encoding="utf-8"))
    payloads["adamw.json"] = adamw_fixture(root)
    return payloads


def generate(out_dir: Path) -> dict[str, bytes]:
    out_dir.mkdir(parents=True, exist_ok=True)
    payloads = generate_torch_fixtures(out_dir)
    payloads["lm_init.json"] = lm_init_fixture()
    payloads["training_calibration.json"] = training_calibration_fixture(repo_root())
    files = {}
    for name, payload in payloads.items():
        files[name] = dump(payload)
    files["manifest.json"] = dump(manifest(files, payloads))
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    return files


def check(committed: Path) -> int:
    with tempfile.TemporaryDirectory(prefix="cra-fixtures-a-") as first:
        first_files = generate(Path(first))
    with tempfile.TemporaryDirectory(prefix="cra-fixtures-b-") as second:
        second_files = generate(Path(second))

    problems = []
    for name in FIXTURE_FILES:
        if first_files[name] != second_files[name]:
            problems.append(f"{name}: two regenerations differ")
        expected_path = committed / name
        if not expected_path.is_file():
            problems.append(f"{name}: committed fixture missing")
            continue
        committed_bytes = expected_path.read_bytes()
        if committed_bytes != first_files[name]:
            problems.append(f"{name}: committed bytes differ from regeneration")
        payload = json.loads(committed_bytes)
        if name == "manifest.json":
            continue
        digest = hashlib.sha256(committed_bytes).hexdigest()
        manifest_payload = json.loads((committed / "manifest.json").read_text(encoding="utf-8"))
        recorded = manifest_payload["files"].get(name, {}).get("sha256")
        if recorded != digest:
            problems.append(f"{name}: manifest sha256 {recorded} != {digest}")
    if problems:
        for problem in problems:
            print(f"FAIL {problem}", file=sys.stderr)
        return 1
    print(f"OK {len(FIXTURE_FILES)} fixtures match the committed bytes and manifest")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "tests/fixtures"),
        help="fixture output directory (default: crate tests/fixtures)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate twice and compare with the committed fixtures and manifest",
    )
    args = parser.parse_args()
    committed = repo_root() / "crates/cra-general/tests/fixtures"
    if args.check:
        return check(committed)
    generate(Path(args.out))
    print(f"wrote fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
