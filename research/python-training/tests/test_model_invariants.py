"""Causality, padding and batch isolation, chunking and determinism."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_utils import build_model, case_tensors, load_case  # noqa: E402

from cra_training.model import Backend, causal_loss, causal_targets  # noqa: E402


class ModelInvariants(unittest.TestCase):
    def setUp(self):
        self.case, _, _ = load_case("C0")
        self.model, self.backend = build_model(self.case, "fp64")
        self.tokens, self.segments, self.lengths = case_tensors(self.case)

    def test_batch_independence(self):
        with torch.no_grad():
            together, _ = self.model(self.tokens, self.segments, backend=self.backend)
            for sample, length in enumerate(self.lengths):
                tokens = self.tokens[sample : sample + 1, :length]
                segments = self.segments[sample : sample + 1, :length]
                alone, _ = self.model(tokens, segments, backend=self.backend)
                delta = (together[sample, :length] - alone[0]).abs().max()
                self.assertLess(float(delta), 1e-12, msg=f"sample {sample}")

    def test_padding_invariance(self):
        context = self.model.config.context
        length = self.lengths[0]
        padding = context - length
        tokens = torch.cat(
            [self.tokens[:1, :length], torch.zeros(1, padding, dtype=torch.int64)], dim=1
        )
        segments = torch.cat(
            [self.segments[:1, :length], torch.full((1, padding), -1, dtype=torch.int64)],
            dim=1,
        )
        with torch.no_grad():
            padded, _ = self.model(tokens, segments, backend=self.backend)
            plain, _ = self.model(
                self.tokens[:1, :length],
                self.segments[:1, :length],
                backend=self.backend,
            )
        self.assertLess(float((padded[0, :length] - plain[0]).abs().max()), 1e-12)

    def test_causal_isolation(self):
        tokens = self.tokens.clone()
        segments = self.segments.clone()
        # Change the last valid row of sample 0 (segment 5, no later listener).
        row = self.lengths[0] - 1
        original = int(tokens[0, row])
        tokens[0, row] = (original + 1) % self.model.config.vocab
        with torch.no_grad():
            before, _ = self.model(self.tokens, self.segments, backend=self.backend)
            after, _ = self.model(tokens, segments, backend=self.backend)
        watched = [
            index
            for index in range(row)
            if int(self.segments[0, index]) == int(self.segments[0, row])
        ]
        for index in watched:
            self.assertLess(
                float((before[0, index] - after[0, index]).abs().max()),
                1e-12,
                msg=f"row {index}",
            )

    def test_chunk_size_equivalence(self):
        with torch.no_grad():
            reference, reference_pairs = self.model(
                self.tokens, self.segments, backend=self.backend, record_pairs=True, chunk=64
            )
            for chunk in (1, 3, 7):
                logits, pairs = self.model(
                    self.tokens,
                    self.segments,
                    backend=self.backend,
                    record_pairs=True,
                    chunk=chunk,
                )
                self.assertLess(
                    float((logits - reference).abs().max()), 1e-12, msg=f"chunk {chunk}"
                )
                self.assertEqual(pairs, reference_pairs, msg=f"chunk {chunk} pairs")

    def test_deterministic_repeat(self):
        with torch.no_grad():
            first, pairs_first = self.model(
                self.tokens, self.segments, backend=self.backend, record_pairs=True
            )
            second, pairs_second = self.model(
                self.tokens, self.segments, backend=self.backend, record_pairs=True
            )
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(pairs_first, pairs_second)

    def test_all_padding_sample_is_inert(self):
        length = self.lengths[0]
        tokens = torch.cat(
            [self.tokens[:1, :length], torch.zeros(1, length, dtype=torch.int64)], dim=0
        )
        segments = torch.cat(
            [
                self.segments[:1, :length],
                torch.full((1, length), -1, dtype=torch.int64),
            ],
            dim=0,
        )
        with torch.no_grad():
            logits, _ = self.model(tokens, segments, backend=self.backend)
            alone, _ = self.model(
                self.tokens[:1, :length],
                self.segments[:1, :length],
                backend=self.backend,
            )
        self.assertEqual(float(logits[1].abs().max()), 0.0)
        self.assertLess(float((logits[0] - alone[0]).abs().max()), 1e-12)

    def test_activation_checkpointing_matches_plain_backward(self):
        labels = causal_targets(self.tokens, self.segments)
        logits, _ = self.model(self.tokens, self.segments, backend=self.backend)
        loss = causal_loss(logits, labels)
        plain = torch.autograd.grad(loss, tuple(self.model.parameters()))
        self.model.zero_grad(set_to_none=True)
        for parameter in self.model.parameters():
            parameter.grad = None
        logits_ckpt, _ = self.model(
            self.tokens,
            self.segments,
            backend=self.backend,
            activation_checkpointing=True,
        )
        self.assertLess(float((logits_ckpt - logits).abs().max()), 1e-12)
        loss_ckpt = causal_loss(logits_ckpt, labels)
        checkpointed = torch.autograd.grad(loss_ckpt, tuple(self.model.parameters()))
        for (name, _), first, second in zip(
            self.model.named_parameters(), plain, checkpointed
        ):
            self.assertLess(
                float((first - second).abs().max()),
                1e-11,
                msg=f"checkpointed gradient {name}",
            )

    def test_tensorcore_policies_are_finite_and_differentiable(self):
        for policy in (
            "bf16_tc",
            "tf32",
            "bf16_tc_p1sel",
            "bf16_tc_p1qk",
            "bf16_tc_p1state",
            "bf16_tc_cra_fp32",
        ):
            with self.subTest(policy=policy):
                model, backend = build_model(self.case, policy)
                tokens, segments, _ = case_tensors(self.case)
                labels = causal_targets(tokens, segments)
                logits, ledger = model(
                    tokens,
                    segments,
                    backend=backend,
                    record_pairs=True,
                )
                self.assertTrue(torch.isfinite(logits).all())
                self.assertIsNotNone(ledger)
                loss = causal_loss(logits, labels)
                gradients = torch.autograd.grad(loss, tuple(model.parameters()))
                for name, gradient in zip(dict(model.named_parameters()), gradients):
                    self.assertTrue(torch.isfinite(gradient).all(), msg=name)

    def test_gradients_are_finite_and_present(self):
        labels = causal_targets(self.tokens, self.segments)
        logits, _ = self.model(self.tokens, self.segments, backend=self.backend)
        loss = causal_loss(logits, labels)
        gradients = torch.autograd.grad(loss, tuple(self.model.parameters()))
        total = 0.0
        for name, gradient in zip(dict(self.model.named_parameters()), gradients):
            self.assertTrue(torch.isfinite(gradient).all(), msg=name)
            total += float(gradient.abs().sum())
        self.assertGreater(total, 0.0)


if __name__ == "__main__":
    unittest.main()
