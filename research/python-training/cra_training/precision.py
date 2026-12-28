"""Explicit precision policies for the CRA training backend.

A policy controls each precision-sensitive stage independently instead of a
single global dtype.  Only the fields used by the current execution layer are
active; the remaining fields are fixed to FP32 and are recorded so a checkpoint
and manifest can bind the exact policy.

Selection policies:
  strict       exact FP32 selection (P0/P1)
  autonomous   selection uses the continuous compute precision (P2/TC)
  protected    endpoint/relation scores use the ``endpoint_score`` dtype while
               other continuous GEMMs use ``projection`` (P4 local protection)
  replay       selections come from an FP32 trajectory and are replayed (P3)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class PrecisionPolicy:
    name: str
    storage_dtype: str = "fp32"
    activation_dtype: str = "fp32"
    projection_dtype: str = "fp32"
    endpoint_score_dtype: str = "fp32"
    relation_score_dtype: str = "fp32"
    state_dtype: str = "fp32"
    softmax_dtype: str = "fp32"
    gate_dtype: str = "fp32"
    grad_accum_dtype: str = "fp32"
    master_dtype: str = "fp32"
    gemm_mode: str = "default"
    selection: str = "strict"
    protection: str = "none"
    selection_projections: str = "auto"

    def validate(self) -> None:
        allowed = {
            "storage_dtype": {"fp64", "fp32"},
            "activation_dtype": {"fp32", "bf16", "fp16"},
            "projection_dtype": {"fp32", "tf32", "bf16", "fp16"},
            "endpoint_score_dtype": {"fp32", "tf32", "bf16", "fp16"},
            "relation_score_dtype": {"fp32", "tf32", "bf16", "fp16"},
            "state_dtype": {"fp32", "tf32", "bf16", "fp16"},
            "softmax_dtype": {"fp32"},
            "gate_dtype": {"fp32"},
            "grad_accum_dtype": {"fp32"},
            "master_dtype": {"fp32", "fp64"},
            "gemm_mode": {"default", "tf32", "bf16_tc", "fp16_tc"},
            "selection": {"strict", "autonomous", "protected", "replay"},
            "protection": {
                "none",
                "endpoint_score",
                "endpoint_qk",
                "state",
                "cra_chain",
            },
            "selection_projections": {"auto", "fp32"},
        }
        for field_name, choices in allowed.items():
            if getattr(self, field_name) not in choices:
                raise PolicyError(f"{field_name}={getattr(self, field_name)!r}")
        if self.selection == "replay" and self.endpoint_score_dtype != "fp32":
            raise PolicyError("replay requires an FP32 trajectory")
        if self.protection != "none" and self.selection != "protected":
            raise PolicyError("protection requires selection='protected'")

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


POLICIES: dict[str, PrecisionPolicy] = {}


def _add(policy: PrecisionPolicy) -> None:
    policy.validate()
    POLICIES[policy.name] = policy


_add(PrecisionPolicy("fp64", storage_dtype="fp64", master_dtype="fp64"))
_add(PrecisionPolicy("fp32"))
_add(
    PrecisionPolicy(
        "bf16_simulated",
        activation_dtype="fp32",
        projection_dtype="fp32",
        selection="strict",
    )
)
_add(
    PrecisionPolicy(
        "bf16_native",
        activation_dtype="bf16",
        projection_dtype="bf16",
        selection="autonomous",
        gemm_mode="bf16_tc",
    )
)
_add(
    PrecisionPolicy(
        "bf16_tc",
        activation_dtype="fp32",
        projection_dtype="bf16",
        endpoint_score_dtype="bf16",
        relation_score_dtype="bf16",
        state_dtype="bf16",
        selection="autonomous",
        gemm_mode="bf16_tc",
    )
)
_add(
    PrecisionPolicy(
        "fp16_tc",
        activation_dtype="fp32",
        projection_dtype="fp16",
        endpoint_score_dtype="fp16",
        relation_score_dtype="fp16",
        state_dtype="fp16",
        selection="autonomous",
        gemm_mode="fp16_tc",
    )
)
_add(
    PrecisionPolicy(
        "tf32",
        projection_dtype="tf32",
        endpoint_score_dtype="tf32",
        relation_score_dtype="tf32",
        state_dtype="tf32",
        selection="autonomous",
        gemm_mode="tf32",
    )
)
for prefix, projection in (("bf16_tc", "bf16"), ("fp16_tc", "fp16"), ("tf32", "tf32")):
    _add(
        PrecisionPolicy(
            f"{prefix}_p1sel",
            projection_dtype=projection,
            endpoint_score_dtype="fp32",
            relation_score_dtype=projection,
            state_dtype=projection,
            selection="protected",
            protection="endpoint_score",
            gemm_mode="bf16_tc" if projection == "bf16" else ("fp16_tc" if projection == "fp16" else "tf32"),
        )
    )
for prefix, projection, mode in (
    ("bf16_tc", "bf16", "bf16_tc"),
    ("fp16_tc", "fp16", "fp16_tc"),
    ("tf32", "tf32", "tf32"),
):
    _add(
        PrecisionPolicy(
            f"{prefix}_p1qk",
            projection_dtype=projection,
            endpoint_score_dtype="fp32",
            relation_score_dtype=projection,
            state_dtype=projection,
            selection="protected",
            protection="endpoint_qk",
            selection_projections="fp32",
            gemm_mode=mode,
        )
    )
    _add(
        PrecisionPolicy(
            f"{prefix}_p1state",
            projection_dtype=projection,
            endpoint_score_dtype=projection,
            relation_score_dtype=projection,
            state_dtype="fp32",
            selection="protected",
            protection="state",
            gemm_mode=mode,
        )
    )
for prefix, projection in (("bf16", "bf16"), ("fp16", "fp16")):
    _add(
        PrecisionPolicy(
            f"p3_{prefix}",
            activation_dtype="fp32",
            projection_dtype=projection,
            endpoint_score_dtype="fp32",
            relation_score_dtype=projection,
            selection="replay",
            gemm_mode="bf16_tc" if projection == "bf16" else "fp16_tc",
        )
    )
_add(
    PrecisionPolicy(
        "bf16_tc_cra_fp32",
        projection_dtype="bf16",
        endpoint_score_dtype="fp32",
        relation_score_dtype="fp32",
        selection="protected",
        protection="cra_chain",
        selection_projections="fp32",
        gemm_mode="bf16_tc",
    )
)


def get_policy(name: str) -> PrecisionPolicy:
    try:
        return POLICIES[name]
    except KeyError as error:
        raise PolicyError(f"unknown precision policy {name!r}") from error


def validate_device(name: str, device_type: str) -> None:
    """Fail closed instead of silently running a TC policy without Tensor Cores.

    ``bf16_simulated`` is an FP32-emulated numerical stand-in and is allowed on
    CPU; every ``*_tc``/``tf32`` policy claims hardware Tensor Core execution and
    must be rejected when CUDA is unavailable.
    """

    spec = get_policy(name)
    if spec.gemm_mode in {"bf16_tc", "fp16_tc", "tf32"} and device_type != "cuda":
        raise PolicyError(
            f"{name} requires CUDA Tensor Cores; refusing device {device_type!r}"
        )


def all_policies() -> dict[str, dict[str, Any]]:
    return {name: policy.to_json() for name, policy in sorted(POLICIES.items())}
