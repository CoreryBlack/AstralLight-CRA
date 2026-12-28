"""Parameter inventory and report gating (fail-closed)."""

from __future__ import annotations

import unittest

import torch

from cra_training.config import (
    ARM_CRA,
    ARM_LOOP,
    ARM_TRANSFORMER,
    PARAM_MATCHED_C0_FFN,
    Profile,
    config_for,
)
from cra_training.manifest import GATE_ITEMS, GateLedger, TrainingManifest, CheckpointLadder
from cra_training.model import ThreeArmDecoder
from cra_training.runtime import TrainingAuthorization, TrainingError

EXPECTED = {
    (Profile.SAME_BACKBONE, ARM_TRANSFORMER): 45_101_568,
    (Profile.SAME_BACKBONE, ARM_LOOP): 45_101_568,
    (Profile.SAME_BACKBONE, ARM_CRA): 48_758_808,
    (Profile.PARAM_MATCHED, ARM_TRANSFORMER): 45_101_568,
    (Profile.PARAM_MATCHED, ARM_LOOP): 45_101_568,
    (Profile.PARAM_MATCHED, ARM_CRA): 45_219_864,
}


class ParameterInventory(unittest.TestCase):
    def test_archived_parameter_counts(self):
        for (profile, arm), expected in EXPECTED.items():
            with self.subTest(profile=profile, arm=arm):
                config = config_for(arm, profile)
                model = ThreeArmDecoder(config, arm)
                self.assertEqual(model.parameter_count(), expected)
                if profile == Profile.PARAM_MATCHED and arm == ARM_CRA:
                    self.assertEqual(config.ffn, PARAM_MATCHED_C0_FFN)

    def test_shared_prefix_parameters_match(self):
        # L0 must be exactly T0's parameter set; only execution count differs.
        t0 = ThreeArmDecoder(config_for(ARM_TRANSFORMER), ARM_TRANSFORMER)
        l0 = ThreeArmDecoder(config_for(ARM_LOOP), ARM_LOOP)
        self.assertEqual(
            {name for name, _ in t0.named_parameters()},
            {name for name, _ in l0.named_parameters()},
        )
        self.assertEqual(len(t0.stages()), 12)
        self.assertEqual(len(l0.stages()), 15)
        self.assertEqual(
            [stage["block"] for stage in l0.stages() if stage["execution"] == 2],
            [4, 8, 12],
        )

    def test_python_rust_tensor_mapping_is_identity(self):
        import json

        from parity_utils import REPOSITORY

        archive = json.loads(
            (
                REPOSITORY
                / "experiments/verification/forward/three-arm-cpu-v1/model-inventory.json"
            ).read_text()
        )
        for arm in (ARM_TRANSFORMER, ARM_LOOP, ARM_CRA):
            with self.subTest(arm=arm):
                rust = next(item for item in archive["models"] if item["arm"] == arm)
                model = ThreeArmDecoder(config_for(arm, Profile.SAME_BACKBONE), arm)
                rust_tensors = {
                    tensor["name"]: tensor["shape"] for tensor in rust["tensors"]
                }
                python_tensors = {
                    name: list(parameter.shape)
                    for name, parameter in model.named_parameters()
                }
                self.assertEqual(set(rust_tensors), set(python_tensors))
                self.assertEqual(rust_tensors, python_tensors)
                self.assertEqual(rust["stages"], model.stages())
                self.assertEqual(rust["parameter_count"], model.parameter_count())

    def test_cra_has_expected_tensor_names(self):
        config = config_for(ARM_CRA, Profile.SAME_BACKBONE)
        model = ThreeArmDecoder(config, ARM_CRA)
        names = {name for name, _ in model.named_parameters()}
        for suffix in (
            "pair_left",
            "pair_right",
            "pair_query",
            "pair_value",
            "pair_gate",
            "pair_bias",
            "write_gate",
            "write_bias",
            "write_delta",
            "pool_input",
            "pool_state",
            "slot_initial",
            "state_query",
        ):
            self.assertIn(f"block.4.attention.head.0.{suffix}", names)
        for slot in range(config.slots):
            self.assertIn(f"block.4.attention.head.0.slot.{slot}.embedding", names)


class FormalSpecSmoke(unittest.TestCase):
    def test_formal_45m_forward_backward_is_finite(self):
        config = config_for(ARM_CRA, Profile.PARAM_MATCHED)
        model = ThreeArmDecoder(config, ARM_CRA)
        torch.manual_seed(0)
        tokens = torch.randint(0, config.vocab, (1, 16))
        segments = torch.zeros_like(tokens)
        logits, ledger = model(tokens, segments, record_pairs=True)
        self.assertEqual(logits.shape, (1, 16, config.vocab))
        self.assertTrue(torch.isfinite(logits).all())
        reads = ledger[0]
        self.assertEqual(
            len(reads),
            len(config.selected) * tokens.shape[1] * config.heads * config.rounds * config.slots,
        )
        self.assertTrue(all(len(read) <= config.pair_cap for read in reads))
        loss = logits.float().sum() * 0.0 + logits[:, -1].logsumexp(-1).mean()
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        for name, gradient in zip(dict(model.named_parameters()), gradients):
            self.assertTrue(torch.isfinite(gradient).all(), msg=name)


class FailClosedGates(unittest.TestCase):
    def test_formal_authorization_requires_pass(self):
        for kwargs in (
            {},
            {"gate0_status": "PARTIAL", "corpus_admitted": True, "tokenizer_frozen": True},
            {"gate0_status": "PASS", "corpus_admitted": False, "tokenizer_frozen": True},
            {"gate0_status": "PASS", "corpus_admitted": True, "tokenizer_frozen": False},
        ):
            with self.assertRaises(TrainingError):
                TrainingAuthorization(profile="formal", **kwargs).validate()
        TrainingAuthorization(
            profile="formal",
            gate0_status="PASS",
            corpus_admitted=True,
            tokenizer_frozen=True,
        ).validate()

    def test_synthetic_profile_is_explicit(self):
        TrainingAuthorization(profile="synthetic").validate()

    def test_gate_ledger_defaults_to_not_run(self):
        ledger = GateLedger()
        self.assertFalse(ledger.all_pass())
        self.assertEqual(len(ledger.missing()), len(GATE_ITEMS))
        with self.assertRaises(Exception):
            ledger.set("frozen_cra_math", "PASSED", "typo")
        for item in GATE_ITEMS:
            ledger.set(item, "PASS", "evidence")
        self.assertTrue(ledger.all_pass())

    def test_manifest_hash_is_stable_and_requires_three_arms(self):
        digest = "0" * 64
        manifest = TrainingManifest(
            name="x",
            profile="param_matched",
            arms=("T0", "L0", "C0"),
            seed=1,
            corpus_manifest_sha256=digest,
            tokenizer_sha256=digest,
            evaluation_protocol="evaluation_protocol.yaml",
            data_stream_sha256=digest,
        )
        first = manifest.sha256()
        self.assertEqual(first, manifest.sha256())
        manifest.freeze()
        self.assertEqual(first, manifest.sha256())
        with self.assertRaises(Exception):
            TrainingManifest(
                name="x",
                profile="param_matched",
                arms=("T0", "L0"),
                seed=1,
                corpus_manifest_sha256=digest,
                tokenizer_sha256=digest,
                evaluation_protocol="e",
                data_stream_sha256=digest,
            ).validate()
        with self.assertRaises(Exception):
            CheckpointLadder((1, 4, 4)).validate()


if __name__ == "__main__":
    unittest.main()
