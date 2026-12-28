"""Gradient accumulation through the runtime matches a manual two-microbatch step."""

from __future__ import annotations

import hashlib
import unittest

import torch

from cra_training.config import ModelConfig
from cra_training.data import PackedStream, Packing, batch_tensors
from cra_training.model import ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig, CosineSchedule, ScheduleConfig
from cra_training.runtime import TrainConfig, Trainer, TrainingAuthorization

TINY = ModelConfig(
    width=8,
    heads=2,
    ffn=16,
    blocks=3,
    vocab=32,
    context=8,
    selected=(1, 2, 3),
    relation=3,
    slot_width=4,
    slots=3,
    shortlist=3,
    pair_cap=4,
    rounds=2,
)

DOCUMENTS = [
    [1, 2, 3, 4],
    [5, 6, 7],
    [8, 9, 10, 11, 12],
    [13, 14, 15],
    [16, 17, 18, 19, 20, 21],
    [22, 23, 24, 25],
]


class StubStream:
    def __init__(self, batches):
        self.batches = batches
        self.index = 0

    def next_batch(self):
        if self.index >= len(self.batches):
            return None
        batch = self.batches[self.index]
        self.index += 1
        return batch


class AccumulationTest(unittest.TestCase):
    def test_two_microbatches_match_manual_step(self):
        stream = PackedStream(DOCUMENTS, Packing(context=8, rows_per_batch=2, vocab=32), 3)
        first = stream.next_batch()
        second = stream.next_batch()
        assert first is not None and second is not None

        model = ThreeArmDecoder(TINY, "C0")
        model.initialize(seed=5)
        optimizer = AdamW(
            list(model.named_parameters()),
            AdamWConfig(beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.1, max_grad_norm=1.0),
        )
        scheduler = CosineSchedule(
            ScheduleConfig(peak_lr=1e-3, min_lr=1e-4, warmup_steps=4, total_steps=20)
        )
        from cra_training.checkpoint import CheckpointIdentity

        identity = CheckpointIdentity(
            run_name="accumulation-test",
            arm="C0",
            config=TINY,
            precision="fp64",
            data_sha256=hashlib.sha256(b"accumulation").hexdigest(),
            tokenizer_sha256=hashlib.sha256(b"synthetic").hexdigest(),
            source_revision="test",
            torch_version=str(torch.__version__),
        )
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            stream=StubStream([first, second]),
            config=TrainConfig(
                context=8, rows_per_batch=2, accumulation_steps=2, precision="fp64"
            ),
            authorization=TrainingAuthorization(profile="synthetic"),
            identity=identity,
            device="cpu",
        )

        manual = ThreeArmDecoder(TINY, "C0").double()
        manual.load_state_dict(model.state_dict())
        manual_optimizer = AdamW(
            list(manual.named_parameters()),
            AdamWConfig(beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.1, max_grad_norm=1.0),
        )
        for rows in (first, second):
            tokens, segments = batch_tensors(rows)
            labels = causal_targets(tokens, segments)
            logits, _ = manual(tokens, segments)
            loss = causal_loss(logits, labels)
            (loss / 2.0).backward()
        learning_rate = scheduler.learning_rate(0)
        manual_optimizer.step(learning_rate)

        metrics = trainer.step()
        self.assertEqual(metrics["step"], 1)
        self.assertAlmostEqual(
            metrics["grad_norm"], manual_optimizer.last_grad_norm, delta=1e-12
        )
        for (name, parameter), manual_parameter in zip(
            model.named_parameters(), manual.parameters()
        ):
            self.assertLess(
                float((parameter - manual_parameter).abs().max()),
                1e-12,
                msg=f"accumulated weight {name}",
            )


if __name__ == "__main__":
    unittest.main()
