"""P3 trajectory capture and fixed-index replay."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_utils import build_model, case_tensors, load_case  # noqa: E402

from cra_training.model import Backend  # noqa: E402


class TrajectoryReplay(unittest.TestCase):
    def test_capture_and_replay_is_pair_exact(self):
        case, _, _ = load_case("C0")
        model, _ = build_model(case, "fp32")
        tokens, segments, _ = case_tensors(case)
        with torch.no_grad():
            reference, reference_ledger = model(
                tokens, segments, backend=Backend("fp32"), record_pairs=True
            )
            _ = model(
                tokens,
                segments,
                backend=Backend("fp32"),
                record_trajectory=True,
            )
            trajectory = model.trajectory
            self.assertIsNotNone(trajectory)
            self.assertEqual(len(trajectory), 3)  # three CRA layers
            self.assertTrue(all(len(block) == 2 for block in trajectory))

            for policy in ("fp32", "bf16_tc"):
                replayed, ledger = model(
                    tokens,
                    segments,
                    backend=Backend(policy),
                    record_pairs=True,
                    replay_trajectory=trajectory,
                )
                self.assertTrue(torch.isfinite(replayed).all())
                self.assertEqual(ledger, reference_ledger, msg=policy)
                if policy == "fp32":
                    # P3 fixes only the discrete trajectory; the forced read
                    # path is a different (P-level) continuous aggregation, so
                    # FP32 logits may differ at FP32 rounding scale.
                    self.assertLess(
                        float((replayed - reference).abs().max()), 2e-5
                    )

    def test_replay_rejects_wrong_layer_count(self):
        case, _, _ = load_case("C0")
        model, _ = build_model(case, "fp32")
        tokens, segments, _ = case_tensors(case)
        with torch.no_grad():
            model(tokens, segments, backend=Backend("fp32"), record_trajectory=True)
            trajectory = model.trajectory
            with self.assertRaises(ValueError):
                model(
                    tokens,
                    segments,
                    backend=Backend("fp32"),
                    replay_trajectory=trajectory[:2],  # type: ignore[index]
                )


if __name__ == "__main__":
    unittest.main()
