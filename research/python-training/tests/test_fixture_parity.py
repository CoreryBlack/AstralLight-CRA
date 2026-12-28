"""Numerical parity of the vectorized backend against the archived oracle."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_utils import (  # noqa: E402
    TOLERANCE,
    flatten_valid,
    load_case,
    run_case,
)

from cra_training.config import ARMS  # noqa: E402


class FixtureParity(unittest.TestCase):
    def test_three_arm_fp64_logits_loss_gradients(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                case, reference, rust = load_case(arm)
                result = run_case(case, "fp64")
                expected = reference["fp64"]
                lengths = result["lengths"]
                ours = flatten_valid(result["logits"].double(), lengths)
                target = torch.tensor(
                    [row for sample in expected["logits"] for row in sample],
                    dtype=torch.float64,
                )
                self.assertLess(
                    float((ours - target).abs().max()), TOLERANCE["fp64"]
                )
                self.assertAlmostEqual(
                    float(result["loss"]), expected["mean_loss"], delta=1e-12
                )
                for name, gradient in result["gradients"].items():
                    wanted = torch.tensor(
                        expected["gradients"][name], dtype=torch.float64
                    ).reshape(gradient.shape)
                    self.assertLess(
                        float((gradient.detach().double() - wanted).abs().max()),
                        TOLERANCE["fp64"],
                        msg=f"{arm} gradient {name}",
                    )
                # The archived Rust logits are recorded at FP32 precision.
                rust_target = torch.tensor(
                    [row for sample in rust["logits"] for row in sample],
                    dtype=torch.float64,
                )
                self.assertLess(float((ours - rust_target).abs().max()), 1e-11)

    def test_c0_ordered_pair_ledger_matches(self):
        case, reference, rust = load_case("C0")
        result = run_case(case, "fp64", record_pairs=True)
        ours = result["pairs"]
        expected = reference["fp64"]["pairs"]
        self.assertEqual(len(ours), len(expected))
        for sample, (got, want) in enumerate(zip(ours, expected)):
            self.assertEqual(len(got), len(want), msg=f"sample {sample} read count")
            for index, (pair_reads, wanted) in enumerate(zip(got, want)):
                as_lists = [list(pair) for pair in pair_reads]
                self.assertEqual(as_lists, wanted, msg=f"sample {sample} read {index}")
        self.assertEqual(expected, rust["pairs"])

    def test_fp32_logits_loss_gradients_and_pairs(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                case, reference, _ = load_case(arm)
                result = run_case(case, "fp32")
                expected = reference["fp32"]
                lengths = result["lengths"]
                ours = flatten_valid(result["logits"].float(), lengths)
                target = torch.tensor(
                    [row for sample in expected["logits"] for row in sample],
                    dtype=torch.float32,
                )
                self.assertLess(float((ours - target).abs().max()), TOLERANCE["fp32"])
                self.assertAlmostEqual(
                    float(result["loss"]), expected["mean_loss"], delta=1e-5
                )
                for name, gradient in result["gradients"].items():
                    wanted = torch.tensor(
                        expected["gradients"][name], dtype=torch.float32
                    ).reshape(gradient.shape)
                    self.assertLess(
                        float((gradient.detach().float() - wanted).abs().max()),
                        TOLERANCE["fp32"],
                        msg=f"{arm} gradient {name}",
                    )
                if arm == "C0":
                    self.assertEqual(
                        [list(map(list, read)) for read in result["pairs"][0]],
                        expected["pairs"][0],
                        msg="fp32 pair ledger",
                    )


if __name__ == "__main__":
    unittest.main()
