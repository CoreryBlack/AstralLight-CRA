"""Emit the Python↔Rust tensor mapping candidate and verify name/shape identity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cra_training.config import ARMS, Profile, config_for
from cra_training.model import ThreeArmDecoder

REPOSITORY = Path(__file__).resolve().parents[3]
ARCHIVES = {
    Profile.SAME_BACKBONE: (
        REPOSITORY
        / "experiments/verification/forward/three-arm-cpu-v1/model-inventory.json",
        "models",
    ),
    Profile.PARAM_MATCHED: (
        REPOSITORY
        / "experiments/verification/forward/three-arm-parameter-control-cpu-v1/parameter-control.json",
        "models",
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(profile: str, path: Path, key: str) -> tuple[dict, bool]:
    archived = json.loads(path.read_text())
    arms = {}
    identical = True
    for arm in ARMS:
        rust = next(item for item in archived[key] if item["arm"] == arm)
        model = ThreeArmDecoder(config_for(arm, profile), arm)
        rust_tensors = {tensor["name"]: tensor["shape"] for tensor in rust["tensors"]}
        python_tensors = {
            name: list(parameter.shape) for name, parameter in model.named_parameters()
        }
        names_equal = set(rust_tensors) == set(python_tensors)
        shapes_equal = names_equal and all(
            rust_tensors[name] == python_tensors[name] for name in rust_tensors
        )
        stages_equal = rust["stages"] == model.stages()
        counts_equal = rust["parameter_count"] == model.parameter_count()
        identical = identical and names_equal and shapes_equal and stages_equal and counts_equal
        arms[arm] = {
            "rust_parameter_count": rust["parameter_count"],
            "python_parameter_count": model.parameter_count(),
            "parameter_count_equal": counts_equal,
            "tensor_name_set_equal": names_equal,
            "tensor_shapes_equal": shapes_equal,
            "stage_schedule_equal": stages_equal,
            "name_mapping": "identity" if names_equal and shapes_equal else "mismatch",
            "rust_dtype": "f64",
            "python_dtype_default": "f32 (training), f64 for parity",
            "tensors": (
                [
                    {
                        "name": name,
                        "shape": python_tensors[name],
                        "rust_shape": rust_tensors.get(name),
                    }
                    for name in sorted(python_tensors)
                ]
                if names_equal and shapes_equal
                else []
            ),
        }
    return arms, identical


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    profiles = {}
    all_identical = True
    for profile, (path, key) in ARCHIVES.items():
        arms, identical = compare(profile, path, key)
        all_identical = all_identical and identical
        profiles[profile] = {
            "archive": str(path.relative_to(REPOSITORY)),
            "archive_sha256": sha256_file(path),
            "identity_mapping_verified": identical,
            "arms": arms,
        }

    payload = {
        "schema": "cra-python-rust-weight-map-v1",
        "status": "candidate_unverified_cross_backend_load",
        "identity_mapping_verified": all_identical,
        "profiles": profiles,
        "not_verified": [
            "loading a Rust f64 state into the Python trainer (no adapter executed)",
            "dtype conversion round-trip and its numerical effect",
            "AdamW first/second moment transfer",
            "checkpoint container compatibility (Rust JSON magic vs torch.save)",
            "config/run hash binding across backends",
        ],
        "contract": [
            "map by exact tensor name; no silent renames or fuzzy matching",
            "require identical name sets, shapes and parameter count before loading",
            "convert dtype explicitly (Rust f64 <-> Python f32/f64); never cast implicitly",
            "reject unknown, missing or shape-mismatched tensors",
            "treat cross-backend checkpoints as candidate capability until a full round-trip test exists",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "identity_mapping_verified": all_identical,
                "profiles": {
                    profile: {
                        arm: {
                            "count": data["python_parameter_count"],
                            "names": data["tensor_name_set_equal"],
                            "shapes": data["tensor_shapes_equal"],
                            "stages": data["stage_schedule_equal"],
                        }
                        for arm, data in profiles[profile]["arms"].items()
                    }
                    for profile in profiles
                },
            },
            indent=2,
        )
    )
    if not all_identical:
        raise SystemExit("tensor mapping is not identical; inspect the mapping JSON")


if __name__ == "__main__":
    main()
