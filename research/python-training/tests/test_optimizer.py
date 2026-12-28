"""AdamW and the learning-rate schedule against the archived oracle."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_utils import ADAMW_FIXTURE  # noqa: E402

from cra_training.optimizer import (  # noqa: E402
    AdamW,
    AdamWConfig,
    CosineSchedule,
    ScheduleConfig,
)


class OptimizerParity(unittest.TestCase):
    def test_archived_multi_step_updates_and_moments(self):
        case = json.loads((ADAMW_FIXTURE / "input.json").read_text())
        oracle = json.loads((ADAMW_FIXTURE / "torch.json").read_text())
        config = AdamWConfig(**case["config"])
        parameters = {
            name: torch.nn.Parameter(
                torch.tensor(spec["values"], dtype=torch.float64)
            )
            for name, spec in case["parameters"].items()
        }
        optimizer = AdamW(
            [(name, parameter) for name, parameter in parameters.items()], config
        )
        # The archived decay flags come from the fixture, not from rank.
        for name, spec in case["parameters"].items():
            optimizer.decay[name] = bool(spec["decay"])
        for entry, expected in zip(case["updates"], oracle["steps"]):
            for name, parameter in parameters.items():
                parameter.grad = torch.tensor(
                    entry["gradients"][name], dtype=torch.float64
                )
            optimizer.step(entry["lr"])
            self.assertAlmostEqual(
                optimizer.last_grad_norm, expected["grad_norm"], delta=1e-12
            )
            self.assertAlmostEqual(
                optimizer.last_clip, expected["clipping_scale"], delta=1e-12
            )
            for name in parameters:
                wanted = expected["tensors"][name]
                self.assertLess(
                    float(
                        (
                            parameters[name].detach()
                            - torch.tensor(wanted["values"], dtype=torch.float64)
                        )
                        .abs()
                        .max()
                    ),
                    1e-14,
                    msg=f"weights {name}",
                )
                self.assertLess(
                    float(
                        (
                            optimizer.first[name]
                            - torch.tensor(wanted["m"], dtype=torch.float64)
                        )
                        .abs()
                        .max()
                    ),
                    1e-14,
                    msg=f"first moment {name}",
                )
                self.assertLess(
                    float(
                        (
                            optimizer.second[name]
                            - torch.tensor(wanted["v"], dtype=torch.float64)
                        )
                        .abs()
                        .max()
                    ),
                    1e-14,
                    msg=f"second moment {name}",
                )

    def test_nonfinite_gradient_is_rejected(self):
        parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        optimizer = AdamW([("p", parameter)], AdamWConfig())
        parameter.grad = torch.tensor([float("nan"), 1.0], dtype=torch.float64)
        with self.assertRaises(Exception):
            optimizer.step(1e-3)


class ScheduleTest(unittest.TestCase):
    def test_warmup_and_decay(self):
        schedule = CosineSchedule(
            ScheduleConfig(peak_lr=1.0, min_lr=0.0, warmup_steps=10, total_steps=110)
        )
        rates = [schedule.advance() for _ in range(110)]
        self.assertAlmostEqual(rates[0], 0.1)
        self.assertAlmostEqual(rates[9], 1.0)
        self.assertAlmostEqual(rates[109], 0.0, delta=1e-12)
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(rates[9:], rates[10:])))


if __name__ == "__main__":
    unittest.main()
