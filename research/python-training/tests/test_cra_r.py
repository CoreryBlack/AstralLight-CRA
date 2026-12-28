"""CRA-R/0.1 wiring: zero parameters, continuous rescoring, hard-table boundary."""

from __future__ import annotations

import unittest

import torch

from cra_training.config import ModelConfig, Profile, config_for
from cra_training.flashcra import make_model
from cra_training.model import Backend, ThreeArmDecoder

CONFIG = dict(
    width=64, heads=2, ffn=96, blocks=3, vocab=128, context=64,
    selected=(1, 2, 3), relation=8, slot_width=16, slots=2,
    shortlist=4, pair_cap=4, rounds=2,
)


def tiny(beta: float) -> ThreeArmDecoder:
    return ThreeArmDecoder(ModelConfig(**CONFIG), "C0", rescore_beta=beta)


class CraRTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.base = tiny(0.0)
        self.beta = tiny(0.25)
        self.beta.load_state_dict(self.base.state_dict())
        self.tokens = torch.randint(3, 128, (2, 12))
        self.segments = torch.zeros_like(self.tokens)

    def test_zero_new_parameters(self) -> None:
        self.assertEqual(set(self.base.state_dict()), set(self.beta.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in self.base.parameters()),
            sum(p.numel() for p in self.beta.parameters()),
        )

    def test_beta_changes_continuous_read(self) -> None:
        logits0, _ = self.base(self.tokens, self.segments, backend=Backend("fp32"))
        logits1, _ = self.beta(self.tokens, self.segments, backend=Backend("fp32"))
        self.assertGreater(float((logits0 - logits1).abs().max()), 1e-3)

    def test_first_round_hard_table_is_unchanged(self) -> None:
        self.base(self.tokens, self.segments, backend=Backend("fp32"), record_trajectory=True)
        first = self.base.trajectory
        self.beta(self.tokens, self.segments, backend=Backend("fp32"), record_trajectory=True)
        second = self.beta.trajectory
        self.assertTrue(torch.equal(first[0][0], second[0][0]))
        # Later blocks receive a changed state through the continuous writeback.
        self.assertFalse(torch.equal(first[2][0], second[2][0]))

    def test_beta_path_reaches_parameters(self) -> None:
        def run(model: ThreeArmDecoder) -> torch.Tensor:
            logits, _ = model(self.tokens, self.segments, backend=Backend("fp32"))
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 128), self.tokens[:, 1:].reshape(-1)
            )
            loss.backward()
            parameter = getattr(model.block, "1").attention.head["0"].pair_query
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            return parameter.grad.clone()

        gradient0 = run(self.base)
        self.base.zero_grad()
        gradient1 = run(self.beta)
        self.assertGreater(float((gradient1 - gradient0).abs().max()), 1e-4)

    def test_make_model_zero_parameter_delta(self) -> None:
        config = config_for("C0", Profile.PARAM_MATCHED)
        plain = make_model(config, "C0", "combined", rescore_beta=0.0)
        rescored = make_model(config, "C0", "combined", rescore_beta=0.25)
        self.assertEqual(set(plain.state_dict()), set(rescored.state_dict()))
        self.assertEqual(
            sum(p.numel() for p in plain.parameters()),
            sum(p.numel() for p in rescored.parameters()),
        )
        self.assertEqual(sum(p.numel() for p in plain.parameters()), 45_219_864)


if __name__ == "__main__":
    unittest.main()
