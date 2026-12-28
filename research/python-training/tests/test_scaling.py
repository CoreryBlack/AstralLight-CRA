"""Progressive width/context ladder through one AdamW step."""

from __future__ import annotations

import os
import unittest

import torch

from cra_training.scaling import profile_stage


class ScalingLadder(unittest.TestCase):
    def _assert_stage(self, name: str):
        metrics = profile_stage(name, arm="C0", device="cpu", precision="fp32")
        self.assertEqual(metrics["status"], "PASS", msg=metrics)
        self.assertTrue(metrics["finite"])
        self.assertGreater(metrics["gradient_norm"], 0.0)
        self.assertGreater(metrics["parameter_count"], 0)

    def test_s0(self):
        self._assert_stage("S0")

    def test_s1(self):
        self._assert_stage("S1")

    def test_s2(self):
        self._assert_stage("S2")

    def test_s3(self):
        self._assert_stage("S3")

    @unittest.skipUnless(
        os.environ.get("CRA_SCALING_S4") == "1",
        "[SKIP] S4 (width 512, context 512) is opt-in on CPU; set CRA_SCALING_S4=1",
    )
    def test_s4(self):
        self._assert_stage("S4")


if __name__ == "__main__":
    unittest.main()
