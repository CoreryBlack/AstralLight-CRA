"""CPU fixtures for formal arithmetic and checkpointing; not launch evidence."""

from __future__ import annotations

import os
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from cra_training.checkpoint import CheckpointError
from cra_training.config import ModelConfig
from cra_training.data import PackedStream, Packing, batch_tensors
from cra_training.flashcra import make_model
from cra_training.formal_batch import EffectiveBatchTrainer, TokenCounts
from cra_training.formal_checkpoint import CheckpointBinding, CheckpointProgress, CheckpointStore
from cra_training.model import causal_targets
from cra_training.optimizer import AdamW, CosineSchedule, OptimizerError, ScheduleConfig
from cra_training.runtime import TrainingError

TINY = ModelConfig(8, 2, 16, 3, 32, 8, (1, 2, 3), 3, 4, 3, 3, 4, 2)
DOCUMENTS = [[1, 2], list(range(1, 13)), [3, 4, 5], [11, 12, 13, 14, 15], list(range(2, 15))]
ZERO = CheckpointProgress(0, TokenCounts(0, 0, 0, 0))


def fixture(documents=DOCUMENTS, accumulation_steps=2, device="cpu"):
    model = make_model(TINY, "T0", "dense-sdpa-math")
    model.initialize(seed=2026)
    model.to(device)
    optimizer = AdamW(model.named_parameters())
    scheduler = CosineSchedule(ScheduleConfig(warmup_steps=1, total_steps=5))
    stream = PackedStream(documents, Packing(8, 1, 32), seed=3)
    return EffectiveBatchTrainer(model, optimizer, scheduler, stream, accumulation_steps)


class EffectiveBatchTest(unittest.TestCase):
    def test_unequal_microbatches_match_one_concatenated_loss_and_update(self):
        trainer = fixture()
        manual = fixture()
        batches = [batch_tensors(manual.stream.next_batch()) for _ in range(2)]
        per_micro = [int((causal_targets(tokens, segments) >= 0).sum()) for tokens, segments in batches]
        self.assertNotEqual(*per_micro)
        tokens, segments = (torch.cat(values) for values in zip(*batches))
        labels = causal_targets(tokens, segments)
        logits, _ = manual.model(tokens, segments)
        mask = labels >= 0
        loss = F.cross_entropy(logits[mask], labels[mask])
        loss.backward()
        manual.optimizer.step(manual.scheduler.learning_rate())

        result = trainer.step()
        self.assertEqual(result.tokens.supervised, sum(per_micro))
        self.assertAlmostEqual(result.loss, float(loss.detach()), places=6)
        for actual, expected in zip(trainer.model.parameters(), manual.model.parameters()):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)

    def test_replayed_context_token_not_counted_twice_in_corpus(self):
        trainer = fixture([list(range(12))])
        self.assertEqual(trainer.step().tokens, TokenCounts(16, 13, 11, 12))

    def test_incomplete_effective_batch_does_not_move_sampler_or_update(self):
        trainer = fixture([[1, 2]])
        before = trainer.stream.checkpoint()
        with patch.object(trainer.model, "forward", wraps=trainer.model.forward) as forward:
            with self.assertRaisesRegex(TrainingError, "complete effective batch"):
                trainer.step()
            forward.assert_not_called()
        self.assertEqual(trainer.stream.checkpoint(), before)
        self.assertEqual(trainer.optimizer.step_count, 0)
        self.assertEqual(trainer.scheduler.step, 0)
        with self.assertRaisesRegex(TrainingError, "verified checkpoint"):
            trainer.step()

    def test_nonfinite_loss_and_gradient_are_refused(self):
        for failure in ("loss", "gradient"):
            with self.subTest(failure=failure):
                trainer = fixture()
                before = trainer.stream.checkpoint()
                if failure == "loss":
                    with patch.object(F, "cross_entropy", return_value=torch.tensor(float("nan"))):
                        with self.assertRaisesRegex(TrainingError, "non-finite supervised loss"):
                            trainer.step()
                    self.assertEqual(trainer.stream.checkpoint(), before)
                else:
                    parameter = next(trainer.model.parameters())
                    hook = parameter.register_hook(lambda grad: torch.full_like(grad, float("nan")))
                    try:
                        with self.assertRaisesRegex(OptimizerError, "non-finite gradient norm"):
                            trainer.step()
                    finally:
                        hook.remove()
                self.assertTrue(trainer.failed)
                self.assertEqual(trainer.optimizer.step_count, 0)
                self.assertEqual(trainer.scheduler.step, 0)

    def test_nonfinite_moment_stops_after_update_without_advancing_schedule(self):
        trainer = fixture()
        original_step = trainer.optimizer.step

        def inject(lr):
            original_step(lr)
            next(iter(trainer.optimizer.second.values())).fill_(float("inf"))

        with patch.object(trainer.optimizer, "step", side_effect=inject):
            with self.assertRaisesRegex(TrainingError, "non-finite parameter or optimizer moment"):
                trainer.step()
        self.assertTrue(trainer.failed)
        self.assertEqual(trainer.scheduler.step, 0)


class CudaEffectiveBatchEdges(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CRA_FORMAL_CHECKPOINT_CUDA") == "1", "explicit A100 edge fixture")
    def test_equal_and_zero_supervision_micros(self):
        for arm in ("T0", "L0", "C0"):
            with self.subTest(arm=arm):
                cfg = replace(TINY, context=4)
                variant = "combined" if arm == "C0" else "dense-sdpa-math"

                def run(documents, accumulation, pad):
                    model = make_model(cfg, arm, variant).cuda()
                    optimizer = AdamW(model.named_parameters())
                    schedule = CosineSchedule(ScheduleConfig(warmup_steps=1, total_steps=5))
                    stream = PackedStream(documents, Packing(4, 1, 32), seed=1)
                    trainer = EffectiveBatchTrainer(model, optimizer, schedule, stream, accumulation)
                    original = stream.next_batch
                    empty = [[(None, -1)] * 4]
                    if pad:
                        calls = iter([empty])

                        def with_empty():
                            batch = next(calls, None)
                            return original() if batch is None else batch

                        stream.next_batch = with_empty
                    return trainer

                equal = run([[1, 2, 3], [4, 5, 6]], 2, False)
                batch1 = equal.stream.next_batch()
                batch2 = equal.stream.next_batch()
                a = int((causal_targets(*batch_tensors(batch1)) >= 0).sum())
                b = int((causal_targets(*batch_tensors(batch2)) >= 0).sum())
                self.assertEqual(a, b)
                equal = run([[1, 2, 3], [4, 5, 6]], 2, False)
                self.assertEqual(equal.step().tokens, TokenCounts(8, 6, 4, 6))

                control = run([[1, 2, 3]], 1, False)
                padded = run([[1, 2, 3]], 2, True)
                base, actual = control.step(), padded.step()
                self.assertEqual(actual.tokens, TokenCounts(8, 3, 2, 3))
                self.assertEqual((base.loss, base.lr), (actual.loss, actual.lr))
                for left, right in zip(control.model.parameters(), padded.model.parameters()):
                    self.assertTrue(torch.equal(left, right))
                self.assertEqual(padded.optimizer.step_count, padded.scheduler.step)
                self.assertEqual(padded.optimizer.step_count, 1)

                empty = run([[1, 2, 3]], 1, True)
                cursor = empty.stream.checkpoint()
                with self.assertRaisesRegex(TrainingError, "no supervised tokens"):
                    empty.step()
                self.assertEqual(empty.stream.checkpoint(), cursor)
                self.assertEqual(empty.optimizer.step_count, 0)
                self.assertEqual(empty.scheduler.step, 0)


class FormalCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.device = "cuda" if os.environ.get("CRA_FORMAL_CHECKPOINT_CUDA") == "1" else "cpu"
        self.trainer = fixture(device=self.device)
        directory = tempfile.TemporaryDirectory(prefix="cra-formal-checkpoint-test-")
        self.addCleanup(directory.cleanup)
        self.primary, self.replica = (Path(directory.name).resolve() / name for name in ("primary", "replica"))
        for root in (self.primary, self.replica):
            root.mkdir()
        self.binding = CheckpointBinding(
            "test-run", "T0", "dense-sdpa-math", "a" * 64,
            self.trainer.stream.input_sha256.hex(), "b" * 64,
        )
        self.store = CheckpointStore(self.primary, self.replica, self.binding)
        self.store.save_trainer(self.trainer, ZERO)

    def test_restart_matches_next_step_and_restores_rng(self):
        progress = CheckpointProgress(1, self.trainer.step().tokens)
        self.store.save_trainer(self.trainer, progress)
        draws = (random.random(), torch.rand(4))
        expected = self.trainer.step()

        resumed = fixture(device=self.device)
        self.assertEqual(self.store.restore_trainer(resumed), progress)
        self.assertEqual(random.random(), draws[0])
        self.assertTrue(torch.equal(torch.rand(4), draws[1]))
        self.assertEqual(resumed.step(), expected)
        self.assertEqual(resumed.stream.checkpoint(), self.trainer.stream.checkpoint())
        self.assertEqual(resumed.scheduler.state_dict(), self.trainer.scheduler.state_dict())
        for left, right in zip(resumed.model.parameters(), self.trainer.model.parameters()):
            self.assertTrue(torch.equal(left, right))
        for key in self.trainer.optimizer.parameters:
            self.assertTrue(torch.equal(resumed.optimizer.first[key], self.trainer.optimizer.first[key]))
            self.assertTrue(torch.equal(resumed.optimizer.second[key], self.trainer.optimizer.second[key]))

    def test_bad_binding_and_corrupt_replica_are_rejected_before_deserializing(self):
        wrong = CheckpointStore(self.primary, self.replica, replace(self.binding, protocol_sha256="c" * 64))
        with patch("cra_training.formal_checkpoint.torch.load") as load:
            with self.assertRaisesRegex(CheckpointError, "binding mismatch"):
                wrong.latest()
            with (self.replica / ZERO.name / "state.pt").open("ab") as handle:
                handle.write(b"corruption")
            with self.assertRaisesRegex(CheckpointError, "checksum mismatch"):
                self.store.latest()
            load.assert_not_called()

    def test_interrupted_second_rename_does_not_promote_checkpoint(self):
        progress = CheckpointProgress(1, self.trainer.step().tokens)
        rename = Path.rename

        def interrupt(source, target):
            if target.parent == self.replica:
                raise OSError("injected second-copy cut")
            return rename(source, target)

        with patch.object(Path, "rename", interrupt):
            with self.assertRaisesRegex(OSError, "second-copy cut"):
                self.store.save_trainer(self.trainer, progress)
        self.assertEqual(self.store.latest()[0], ZERO)
        with self.assertRaisesRegex(CheckpointError, "reconcile"):
            self.store.save_trainer(self.trainer, progress)

    def test_status_verifies_receipt_without_deserializing(self):
        with patch("cra_training.formal_checkpoint.torch.load") as load:
            progress, digest = self.store.current_receipt()
            self.assertEqual(progress, ZERO)
            self.assertEqual(len(digest), 64)
            with (self.replica / ZERO.name / "state.pt").open("ab") as handle:
                handle.write(b"corruption")
            with self.assertRaisesRegex(CheckpointError, "checksum mismatch"):
                self.store.current_receipt()
            load.assert_not_called()

    def test_corrupt_primary_still_identifies_intact_replica_without_promotion(self):
        with (self.primary / ZERO.name / "state.pt").open("ab") as handle:
            handle.write(b"corruption")
        self.assertEqual(self.store.inspect_replicas(0), {"primary": False, "replica": True})
        with self.assertRaisesRegex(CheckpointError, "checksum mismatch"):
            self.store.latest()

    def test_staging_write_failure_does_not_change_latest(self):
        progress = CheckpointProgress(1, self.trainer.step().tokens)

        def interrupt(_payload, handle):
            handle.write(b"partial")
            raise OSError("injected interrupted write")

        with patch("cra_training.formal_checkpoint.torch.save", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "interrupted write"):
                self.store.save_trainer(self.trainer, progress)
        self.assertEqual(self.store.latest()[0], ZERO)
        self.assertFalse((self.primary / progress.name).exists())
        self.assertFalse((self.replica / progress.name).exists())

    def test_false_latest_directory_and_binding_mismatches_are_rejected(self):
        for root in (self.primary, self.replica):
            (root / "step-000000000002").mkdir()
        with self.assertRaisesRegex(CheckpointError, "receipt missing or invalid"):
            self.store.latest()
        self.assertEqual(self.store.load(0)[0], ZERO)
        for changes in ({"stream_sha256": "c" * 64}, {"protocol_sha256": "d" * 64}, {"environment_sha256": "e" * 64}):
            wrong = CheckpointStore(self.primary, self.replica, replace(self.binding, **changes))
            with self.assertRaisesRegex(CheckpointError, "binding mismatch"):
                wrong.load(0)
        with self.assertRaisesRegex(CheckpointError, "execution policy"):
            replace(self.binding, precision="tf32")

    def test_invalid_progress_and_duplicate_publication_are_rejected(self):
        early = CheckpointProgress(1, TokenCounts(16, 12, 10, 11))
        with self.assertRaisesRegex(CheckpointError, "disagree with the trainer"):
            self.store.save_trainer(self.trainer, early)
        with self.assertRaisesRegex(CheckpointError, "progress must increase"):
            self.store.save_trainer(self.trainer, ZERO)


if __name__ == "__main__":
    unittest.main()
