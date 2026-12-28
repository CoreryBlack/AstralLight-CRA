"""Emit the verified three-arm parameter inventory for both profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cra_training.config import (
    ARM_CRA,
    ARM_LOOP,
    ARM_TRANSFORMER,
    ARMS,
    Profile,
    config_for,
)
from cra_training.model import ThreeArmDecoder

REPOSITORY = Path(__file__).resolve().parents[3]


def build(profile: str, arm: str) -> dict:
    config = config_for(arm, profile)
    model = ThreeArmDecoder(config, arm)
    return {
        "arm": arm,
        "profile": profile,
        "config": config.to_json(),
        "parameter_count": model.parameter_count(),
        "stages": model.stages(),
        "tensors": model.parameter_inventory(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    models = [
        build(profile, arm)
        for profile in (Profile.SAME_BACKBONE, Profile.PARAM_MATCHED)
        for arm in ARMS
    ]
    baseline = {
        profile: next(
            item["parameter_count"]
            for item in models
            if item["profile"] == profile and item["arm"] == ARM_TRANSFORMER
        )
        for profile in (Profile.SAME_BACKBONE, Profile.PARAM_MATCHED)
    }
    for item in models:
        item["relative_parameter_difference_vs_t0"] = (
            item["parameter_count"] - baseline[item["profile"]]
        ) / baseline[item["profile"]]

    archived = json.loads(
        (
            REPOSITORY
            / "experiments/verification/forward/three-arm-cpu-v1/model-inventory.json"
        ).read_text()
    )
    archived_counts = {
        item["arm"]: item["parameter_count"] for item in archived["models"]
    }
    control = json.loads(
        (
            REPOSITORY
            / "experiments/verification/forward/three-arm-parameter-control-cpu-v1/parameter-control.json"
        ).read_text()
    )
    control_counts = {
        item["arm"]: item["parameter_count"] for item in control["models"]
    }

    verified = True
    for item in models:
        expected = (
            archived_counts[item["arm"]]
            if item["profile"] == Profile.SAME_BACKBONE
            else control_counts[item["arm"]]
        )
        item["expected_parameter_count"] = expected
        item["matches_archive"] = item["parameter_count"] == expected
        verified = verified and item["matches_archive"]

    payload = {
        "schema": "cra-python-model-inventory-v1",
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "verified_against_archive": verified,
        "archive_sources": [
            "experiments/verification/forward/three-arm-cpu-v1/model-inventory.json",
            "experiments/verification/forward/three-arm-parameter-control-cpu-v1/parameter-control.json",
        ],
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "verified": verified,
                "counts": {
                    f"{item['profile']}/{item['arm']}": item["parameter_count"]
                    for item in models
                },
            },
            indent=2,
        )
    )
    if not verified:
        raise SystemExit("parameter counts do not match the archived evidence")


if __name__ == "__main__":
    main()
