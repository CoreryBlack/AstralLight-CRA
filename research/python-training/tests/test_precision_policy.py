"""Precision policy specification, context isolation and fail-closed behavior."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_utils import build_model, case_tensors, load_case  # noqa: E402

from cra_training.model import Backend  # noqa: E402
from cra_training.precision import (  # noqa: E402
    POLICIES,
    PolicyError,
    PrecisionPolicy,
    all_policies,
    get_policy,
    validate_device,
)

DIMENSIONS = (
    "storage_dtype",
    "activation_dtype",
    "projection_dtype",
    "endpoint_score_dtype",
    "relation_score_dtype",
    "state_dtype",
    "softmax_dtype",
    "gate_dtype",
    "grad_accum_dtype",
    "master_dtype",
    "gemm_mode",
    "selection",
)


class PolicySpecification(unittest.TestCase):
    def test_every_policy_records_all_precision_dimensions(self):
        catalog = all_policies()
        self.assertEqual(set(catalog), set(POLICIES))
        for name, spec in catalog.items():
            for dimension in DIMENSIONS:
                self.assertIn(dimension, spec, msg=f"{name}:{dimension}")

    def test_strict_fp32_has_no_low_precision_dimension(self):
        spec = get_policy("fp32").to_json()
        for dimension in (
            "storage_dtype",
            "activation_dtype",
            "projection_dtype",
            "endpoint_score_dtype",
            "relation_score_dtype",
            "state_dtype",
            "softmax_dtype",
            "gate_dtype",
            "grad_accum_dtype",
            "master_dtype",
        ):
            self.assertEqual(spec[dimension], "fp32", msg=dimension)
        self.assertEqual(spec["gemm_mode"], "default")
        self.assertEqual(spec["selection"], "strict")

    def test_replay_requires_fp32_endpoint_scores(self):
        with self.assertRaises(PolicyError):
            PrecisionPolicy(
                name="bad",
                endpoint_score_dtype="bf16",
                selection="replay",
            ).validate()
        for name in ("p3_bf16", "p3_fp16"):
            self.assertEqual(get_policy(name).endpoint_score_dtype, "fp32")

    def test_tensor_core_policies_reject_cpu(self):
        for name in (
            "bf16_tc",
            "fp16_tc",
            "tf32",
            "bf16_tc_p1sel",
            "bf16_tc_p1state",
            "bf16_tc_cra_fp32",
            "p3_bf16",
        ):
            with self.subTest(policy=name):
                with self.assertRaises(PolicyError):
                    validate_device(name, "cpu")
                validate_device(name, "cuda")
        # The simulated FP32-emulated policy is CPU-safe by construction.
        validate_device("bf16_simulated", "cpu")

    def test_protected_policies_declare_their_protection(self):
        expectations = {
            "bf16_tc_p1sel": "endpoint_score",
            "fp16_tc_p1qk": "endpoint_qk",
            "tf32_p1state": "state",
            "bf16_tc_cra_fp32": "cra_chain",
        }
        for name, protection in expectations.items():
            spec = get_policy(name)
            self.assertEqual(spec.protection, protection, msg=name)
            self.assertEqual(spec.selection, "protected", msg=name)


class ContextIsolation(unittest.TestCase):
    def setUp(self):
        self.case, _, _ = load_case("C0")
        self.model, _ = build_model(self.case, "fp32")
        self.tokens, self.segments, _ = case_tensors(self.case)

    def test_fp32_result_is_unchanged_after_low_precision_forward(self):
        with torch.no_grad():
            reference, reference_pairs = self.model(
                self.tokens,
                self.segments,
                backend=Backend("fp32"),
                record_pairs=True,
            )
            self.model(
                self.tokens,
                self.segments,
                backend=Backend("bf16_tc"),
                record_pairs=True,
            )
            again, again_pairs = self.model(
                self.tokens,
                self.segments,
                backend=Backend("fp32"),
                record_pairs=True,
            )
        self.assertTrue(torch.equal(reference, again))
        self.assertEqual(reference_pairs, again_pairs)

    def test_tf32_flag_is_restored_after_forward(self):
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.no_grad():
                self.model(self.tokens, self.segments, backend=Backend("tf32"))
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def test_same_policy_is_bitwise_reproducible(self):
        for policy in ("bf16_tc", "fp16_tc", "tf32", "bf16_tc_p1state"):
            with self.subTest(policy=policy):
                with torch.no_grad():
                    first, first_pairs = self.model(
                        self.tokens,
                        self.segments,
                        backend=Backend(policy),
                        record_pairs=True,
                    )
                    second, second_pairs = self.model(
                        self.tokens,
                        self.segments,
                        backend=Backend(policy),
                        record_pairs=True,
                    )
                self.assertTrue(torch.equal(first, second), msg=policy)
                self.assertEqual(first_pairs, second_pairs, msg=policy)


class FP16Range(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA fp16 kernels")
    def test_fp16_overflow_is_loud_and_masters_stay_fp32(self):
        backend = Backend("fp16_tc")
        weight = torch.eye(4, device="cuda", dtype=torch.float32)
        value = torch.full((2, 4), 80000.0, device="cuda", dtype=torch.float32)
        result = backend.linear(weight, value)
        # inf operands meet 0 weights, so the GEMM result may be NaN or inf;
        # either way the overflow must not be silently clamped to finite.
        self.assertFalse(bool(torch.isfinite(result).all()))
        self.assertEqual(weight.dtype, torch.float32)
        self.assertEqual(value.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
