"""Python research training backend for CRA-EXP-001 (independent of the oracle)."""

from .config import (
    ARM_CRA,
    ARM_LOOP,
    ARM_TRANSFORMER,
    ARMS,
    CANDIDATE_45M,
    PARAM_MATCHED_C0_FFN,
    ConfigError,
    ModelConfig,
    Profile,
    config_for,
)
from .model import (
    Backend,
    ThreeArmDecoder,
    causal_loss,
    causal_targets,
    cra_attention,
    rms_norm,
    rope,
)
from .selection import SegmentLayout, segment_layout, stable_topk_desc

__all__ = [
    "ARM_CRA",
    "ARM_LOOP",
    "ARM_TRANSFORMER",
    "ARMS",
    "Backend",
    "CANDIDATE_45M",
    "ConfigError",
    "ModelConfig",
    "PARAM_MATCHED_C0_FFN",
    "Profile",
    "SegmentLayout",
    "ThreeArmDecoder",
    "causal_loss",
    "causal_targets",
    "config_for",
    "cra_attention",
    "rms_norm",
    "rope",
    "segment_layout",
    "stable_topk_desc",
]
