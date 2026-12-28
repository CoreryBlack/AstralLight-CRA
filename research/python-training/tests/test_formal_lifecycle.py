"""Synthetic process-level check of the actual update, stop, and resume loop."""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import torch

from cra_training.formal_checkpoint import CheckpointBinding, CheckpointStore
from cra_training.formal_driver import run_updates
from cra_training.formal_offhost import mirror_and_ack
from test_formal_runtime import fixture

SCOPE = "lifecycle-fixture.smoke.T0"


def store_for(root, trainer):
    return CheckpointStore(root / "primary", root / "replica", CheckpointBinding(
        SCOPE, "T0", "dense-sdpa-math", "a" * 64, trainer.stream.input_sha256.hex(), "b" * 64,
    ))


def worker(root, phase):
    random.seed(91 if phase != "resume" else 99)
    torch.manual_seed(92 if phase != "resume" else 100)
    trainer = fixture()
    store = store_for(root, trainer)
    if phase == "pause":
        step = trainer.step

        def signalled_step():
            # Deliver a real signal while inside the first logical update.
            os.kill(os.getpid(), signal.SIGTERM)
            return step()

        trainer.step = signalled_step
    started = time.monotonic()
    run_updates(trainer, store, root / "events.jsonl", SCOPE, resume=phase == "resume",
                stop_steps=2, invocation_stop=2, until=None, started=started,
                deadline=started + 9, reserve_seconds=1, evaluate_at_end=lambda: {"status": "fixture"})


class LocalTransport:
    """Same-machine transport for testing the real mirror and acknowledgement code."""

    def run(self, arguments, output=None):
        if arguments[0] == "cat":
            raw = Path(arguments[1]).read_bytes()
            if output is not None:
                output.write(raw)
            return raw
        return subprocess.check_output([sys.executable, *arguments[1:]], timeout=5)


class FormalLifecycleTest(unittest.TestCase):
    def run_worker(self, root, phase, *, mirror=True):
        training_root = str(Path(__file__).resolve().parents[1])
        inherited = os.environ.get("PYTHONPATH", "")
        environment = dict(os.environ)
        environment["PYTHONPATH"] = training_root + ((os.pathsep + inherited) if inherited else "")
        command = [sys.executable, "-B", str(Path(__file__).resolve()), str(root), phase]
        with (root / (phase + ".log")).open("w+") as output:
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=environment)
            try:
                handled = set()
                until = time.monotonic() + 18
                while process.poll() is None and time.monotonic() < until:
                    path = root / "events.jsonl"
                    if mirror and path.is_file():
                        data = path.read_text()
                        for line in data[:data.rfind("\n") + 1].splitlines():
                            row = json.loads(line)
                            if row["event"] == "mirror_pending" and row["step"] not in handled:
                                proof = mirror_and_ack(LocalTransport(), PurePosixPath(root / "replica"),
                                                       root / "mirror", SCOPE, f"step-{row['step']:012d}", acknowledge=True)
                                self.assertEqual(proof["sha256"], row["sha256"])
                                handled.add(row["step"])
                    time.sleep(.015)
                if process.poll() is None:
                    self.fail("fixture command exceeded its deadline")
                output.seek(0)
                return process.wait(), output.read()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)

    @staticmethod
    def init(root):
        for name in ("primary", "replica", "mirror"):
            (root / name).mkdir(parents=True)

    def test_signal_stops_at_acknowledged_boundary_and_new_process_resumes_exactly(self):
        with tempfile.TemporaryDirectory(prefix="cra-lifecycle-") as name:
            root = Path(name)
            reference, interrupted = root / "reference", root / "interrupted"
            self.init(reference)
            self.init(interrupted)
            for folder, phase in ((reference, "continuous"), (interrupted, "pause"), (interrupted, "resume")):
                code, output = self.run_worker(folder, phase)
                self.assertEqual(code, 0, output)
            rows = [json.loads(line) for line in (interrupted / "events.jsonl").read_text().splitlines()]
            starts = [row for row in rows if row["event"] == "start"]
            stops = [row for row in rows if row["event"] == "stopped"]
            self.assertEqual([row["step"] for row in stops], [1, 2])
            self.assertEqual([row["paused"] for row in stops], [True, False])
            self.assertEqual([row["reached"] for row in stops], [False, True])
            self.assertNotEqual(starts[0]["pid"], starts[1]["pid"])
            self.assertEqual(len([row for row in rows if row["event"] == "validation"]), 1)
            expected, actual = (store_for(folder, fixture()).latest() for folder in (reference, interrupted))
            self.assertEqual(actual[0], expected[0])
            left, right = actual[1], expected[1]
            for field in ("scheduler", "sampler", "global_step", "tokens_seen"):
                if field in left:
                    self.assertEqual(left[field], right[field])
            for field in ("model",):
                for key in left[field]:
                    self.assertTrue(torch.equal(left[field][key], right[field][key]), key)
            for field in ("first", "second"):
                for key, tensor in left["optimizer"][field].items():
                    self.assertTrue(torch.equal(tensor, right["optimizer"][field][key]), key)
            self.assertEqual(left["rng"]["python"], right["rng"]["python"])
            self.assertTrue(torch.equal(left["rng"]["torch_cpu"], right["rng"]["torch_cpu"]))

    def test_missing_offhost_confirmation_never_commits_a_stop(self):
        with tempfile.TemporaryDirectory(prefix="cra-lifecycle-ack-") as name:
            root = Path(name)
            self.init(root)
            trainer = fixture()
            store = store_for(root, trainer)
            started = time.monotonic()
            with patch("cra_training.formal_driver.require_offhost_ack", side_effect=RuntimeError("mirror absent")):
                with self.assertRaisesRegex(RuntimeError, "mirror absent"):
                    run_updates(trainer, store, root / "events.jsonl", SCOPE, resume=False, stop_steps=2,
                                invocation_stop=2, until=None, started=started, deadline=started+9, reserve_seconds=1)
            events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["mirror_pending"])
            self.assertEqual(trainer.optimizer.step_count, 0)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
