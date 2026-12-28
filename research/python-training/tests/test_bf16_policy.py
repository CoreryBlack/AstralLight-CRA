"""Simulated-BF16 policy against the independent mixed-precision oracle."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_utils import (  # noqa: E402
    FIXTURE_ROOT,
    REPOSITORY,
    build_model,
    case_tensors,
    flatten_valid,
    load_case,
)

from cra_training.model import Backend, causal_loss, causal_targets  # noqa: E402

ORACLE = REPOSITORY / "reference/pytorch/decoder.py"


def run_oracle_mixed(case: dict) -> dict:
    process = subprocess.run(
        [sys.executable, str(ORACLE), "--mixed"],
        input=json.dumps(case),
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        raise AssertionError(process.stderr[-4000:])
    return json.loads(process.stdout)


class MixedPrecisionPolicy(unittest.TestCase):
    def test_simulated_bf16_matches_oracle(self):
        case, _, _ = load_case("C0")
        oracle = run_oracle_mixed(case)
        model, backend = build_model(case, "bf16_simulated")
        tokens, segments, lengths = case_tensors(case)
        labels = causal_targets(tokens, segments)
        logits, ledger = model(tokens, segments, backend=backend, record_pairs=True)
        ours = flatten_valid(logits, lengths).double()
        expected = torch.tensor(
            [row for sample in oracle["bf16"]["logits"] for row in sample],
            dtype=torch.float64,
        )
        self.assertLess(float((ours - expected).abs().max()), 5e-6)
        loss = causal_loss(logits, labels)
        self.assertAlmostEqual(
            float(loss), oracle["bf16"]["mean_loss"], delta=5e-6
        )
        expected_pairs = oracle["bf16"]["pairs"]
        for sample in range(len(expected_pairs)):
            self.assertEqual(
                [list(map(list, read)) for read in ledger[sample]],
                expected_pairs[sample],
                msg=f"bf16 pair ledger sample {sample}",
            )

    def test_bf16_policy_is_distinct_from_fp32(self):
        case, _, _ = load_case("C0")
        model32, backend32 = build_model(case, "fp32")
        modelbf, backendbf = build_model(case, "bf16_simulated")
        tokens, segments, _ = case_tensors(case)
        with torch.no_grad():
            fp32_logits, _ = model32(tokens, segments, backend=backend32)
            bf16_logits, _ = modelbf(tokens, segments, backend=backendbf)
        self.assertGreater(float((fp32_logits - bf16_logits).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
