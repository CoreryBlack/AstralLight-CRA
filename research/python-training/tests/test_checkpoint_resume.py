"""Full checkpoint save/restore at an optimizer-step boundary."""

from __future__ import annotations

import hashlib
import random
import tempfile
import unittest
from pathlib import Path

import torch

from cra_training.checkpoint import (
    CheckpointError,
    CheckpointIdentity,
    load_checkpoint,
    save_checkpoint,
)
from cra_training.config import ModelConfig
from cra_training.data import PackedStream, Packing
from cra_training.model import ThreeArmDecoder
from cra_training.optimizer import AdamW, AdamWConfig, CosineSchedule, ScheduleConfig
from cra_training.runtime import TrainConfig, Trainer, TrainingAuthorization

TINY = ModelConfig(
    width=8,
    heads=2,
    ffn=16,
    blocks=3,
    vocab=32,
    context=16,
    selected=(1, 2, 3),
    relation=3,
    slot_width=4,
    slots=3,
    shortlist=3,
    pair_cap=4,
    rounds=2,
)


def documents(seed: int = 5, count: int = 40) -> list[list[int]]:
    generator = random.Random(seed)
    return [
        [generator.randrange(1, 32) for _ in range(generator.randrange(5, 12))]
        for _ in range(count)
    ]


def build(data_seed: int = 11, init_seed: int = 11):
    stream = PackedStream(
        documents(), Packing(context=16, rows_per_batch=2, vocab=32), data_seed
    )
    model = ThreeArmDecoder(TINY, "C0")
    model.initialize(seed=init_seed)
    optimizer = AdamW(
        list(model.named_parameters()),
        AdamWConfig(
            beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.1, max_grad_norm=1.0
        ),
    )
    scheduler = CosineSchedule(
        ScheduleConfig(peak_lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=20)
    )
    identity = CheckpointIdentity(
        run_name="resume-test",
        arm="C0",
        config=TINY,
        precision="fp32",
        data_sha256=stream.input_sha256.hex(),
        tokenizer_sha256=hashlib.sha256(b"synthetic").hexdigest(),
        source_revision="test",
        torch_version=str(torch.__version__),
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        stream=stream,
        config=TrainConfig(context=16, rows_per_batch=2, precision="fp32"),
        authorization=TrainingAuthorization(profile="synthetic"),
        identity=identity,
        device="cpu",
    )
    return trainer, stream, identity


def weights_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        flat = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(bytes(flat.tolist()))
    return digest.hexdigest()


class CheckpointResume(unittest.TestCase):
    def test_complete_resume_is_bit_exact(self):
        trainer, stream, identity = build()
        trainer.run(3)
        saved_tokens = trainer.tokens_seen
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step3.ckpt"
            save_checkpoint(
                path,
                identity=identity,
                model=trainer.model,
                optimizer=trainer.optimizer,
                scheduler=trainer.scheduler,
                stream=stream,
                global_step=trainer.global_step,
                tokens_seen=trainer.tokens_seen,
            )
            continued = trainer.run(2)
            reference_weights = weights_sha256(trainer.model)
            reference_tokens = trainer.tokens_seen

            # A different initialization is overwritten by the checkpoint.
            replay, replay_stream, replay_identity = build(init_seed=999)
            restored = replay.resume(path)
            self.assertEqual(restored["global_step"], 3)
            self.assertEqual(restored["tokens_seen"], saved_tokens)
            self.assertEqual(replay.global_step, 3)
            replayed = replay.run(2)
            self.assertEqual(replay.tokens_seen, reference_tokens)
            self.assertEqual(weights_sha256(replay.model), reference_weights)
            for first, second in zip(continued, replayed):
                self.assertAlmostEqual(first["loss"], second["loss"], delta=1e-12)
                self.assertAlmostEqual(
                    first["grad_norm"], second["grad_norm"], delta=1e-12
                )

    def test_identity_mismatch_rejected(self):
        trainer, stream, identity = build(data_seed=3)
        trainer.run(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step1.ckpt"
            save_checkpoint(
                path,
                identity=identity,
                model=trainer.model,
                optimizer=trainer.optimizer,
                scheduler=trainer.scheduler,
                stream=stream,
                global_step=1,
                tokens_seen=trainer.tokens_seen,
            )
            replay, replay_stream, _ = build(data_seed=4)
            wrong = CheckpointIdentity(
                run_name="other-run",
                arm="C0",
                config=TINY,
                precision="fp32",
                data_sha256=replay_stream.input_sha256.hex(),
                tokenizer_sha256=hashlib.sha256(b"synthetic").hexdigest(),
                source_revision="test",
                torch_version=str(torch.__version__),
            )
            with self.assertRaises(CheckpointError):
                load_checkpoint(
                    path,
                    identity=wrong,
                    model=replay.model,
                    optimizer=replay.optimizer,
                    scheduler=replay.scheduler,
                    stream=replay_stream,
                )

    def test_weights_only_payload_rejected(self):
        trainer, stream, identity = build()
        trainer.run(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step1.ckpt"
            save_checkpoint(
                path,
                identity=identity,
                model=trainer.model,
                optimizer=trainer.optimizer,
                scheduler=trainer.scheduler,
                stream=stream,
                global_step=1,
                tokens_seen=trainer.tokens_seen,
            )
            payload = torch.load(path, map_location="cpu", weights_only=False)
            del payload["optimizer"]
            torch.save(payload, path)
            path.with_suffix(path.suffix + ".sha256").unlink()
            replay, replay_stream, replay_identity = build()
            with self.assertRaises(Exception):
                load_checkpoint(
                    path,
                    identity=replay_identity,
                    model=replay.model,
                    optimizer=replay.optimizer,
                    scheduler=replay.scheduler,
                    stream=replay_stream,
                )


if __name__ == "__main__":
    unittest.main()
