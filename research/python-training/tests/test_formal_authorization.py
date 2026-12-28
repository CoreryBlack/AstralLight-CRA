"""Negative controls for the formal command and data-bound release."""

import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path, PurePosixPath

from cra_training.formal_authorization import _budget_limit, verify_launch
from cra_training.formal_batch import TokenCounts
from cra_training.formal_checkpoint import CheckpointProgress
from cra_training.formal_data_gate import GateError, object_json, verify_handoff
from cra_training.formal_driver import require_offhost_ack, reserve
from cra_training.formal_offhost import pull_checkpoint


class FormalAuthorizationTest(unittest.TestCase):
    def test_ready_string_and_empty_corpus_are_insufficient(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "data-gate-status.json"
            raw = json.dumps({"gate_schema_version": 1, "gate_status": "DATA_READY",
                              "corpus_admitted": True, "admitted_example_count": 0}).encode()
            path.write_bytes(raw)
            with self.assertRaisesRegex(GateError, "zero formally admitted"):
                verify_handoff(path, hashlib.sha256(raw).hexdigest(), vocab=8192, context=1024)
            with self.assertRaisesRegex(GateError, "hash mismatch"):
                verify_handoff(path, "0" * 64, vocab=8192, context=1024)

    def test_handoff_pins_artifact_bytes_without_opening_blind_payload(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)

            def release(filename, payload):
                data = json.dumps(payload).encode() + b"\n"
                (root / filename).write_bytes(data)
                return {"path": filename, "sha256": hashlib.sha256(data).hexdigest()}

            ids = {"bos": 0, "eos": 1, "pad": 2}
            train = release("train.jsonl", {"id": "train-id", "tokens": [0, 3, 1]})
            val = release("development.jsonl", {"id": "dev-id", "tokens": [0, 4, 1]})
            manifest = release("approved.json", {"formal_training_ready": True, "admitted_training_rows": 1})
            train_hash = manifest["sha256"]
            vocab = {f"t{index}": index for index in range(8)}
            tokenizer = release("tokenizer.json", {"model": {"vocab": vocab}, "added_tokens": [
                {"content": f"t{index}", "id": index} for index in ids.values()
            ]})
            token_hash = tokenizer["sha256"]
            refs = {"train_manifest": manifest, "tokenizer": tokenizer}
            refs["tokenizer_manifest"] = release("tokenizer-formal.json", {
                "frozen": True, "fit_split": "train", "train_manifest_sha256": train_hash,
                "fit_input_sha256": "a"*64, "split_index_sha256": "b"*64, "sha256": token_hash,
                "actual_vocab_size": 8, "special_token_ids": ids,
            })
            for key in ("license_audit", "math_audit", "exam_exclusion_receipt", "sealed_evaluation_receipt", "formal_admission_receipt"):
                refs[key] = release(key+".json", {
                    "status": "PASS", "kind": key, "train_manifest_sha256": train_hash,
                    "blind_manifest_sha256": "d"*64, "exclusion_index_sha256": "e"*64,
                    "held_out_payload_must_not_be_opened": "absent.blind.jsonl",
                })
            refs["tokenized_streams"] = release("shards.json", {
                "train_manifest_sha256": train_hash, "tokenizer_sha256": token_hash, "context": 8,
                "packing": "packed-single-pass-v1", "validation_manifest_sha256": "c"*64,
                "train": [train], "validation": [val],
            })
            gate = release("data-gate-status.json", {
                "gate_schema_version": 1, "gate_status": "DATA_READY", "admitted_example_count": 1,
                "corpus_admitted": True, "actual_vocab_size": 8, "context_length": 8, "special_token_ids": ids,
                "packing_policy": {"status": "FROZEN", "id": "packed-single-pass-v1"},
                "supervised_token_counting_policy": {"status": "FROZEN", "id": "within-document-next-token-v1"},
                "train_manifest_hash": train_hash, "tokenizer_hash": token_hash, "development_manifest_hash": "c"*64,
                "blind_test_manifest_hash": "d"*64, "exclusion_index_hash": "e"*64, "release_artifacts": refs,
            })
            data = verify_handoff(root / gate["path"], gate["sha256"], vocab=8, context=8)
            self.assertEqual(list(data.documents("train")[0]), [0, 3, 1])
            self.assertEqual(list(data.documents("validation")[0]), [0, 4, 1])
            with self.assertRaisesRegex(GateError, "only open train"):
                data.documents("blind")
            with (root / train["path"]).open("ab") as handle:
                handle.write(b'{"id":"unapproved","tokens":[0,7]}\n')
            with self.assertRaisesRegex(GateError, "artifact hash mismatch"):
                data.documents("train")

    def test_acceptance_permission_does_not_enable_formal_stage(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "formal-launch-gate.json"
            raw = b'{"format":"cra-formal-launch-v1","decision":"REAL_DATA_ACCEPTANCE_READY"}'
            path.write_bytes(raw)
            with self.assertRaisesRegex(GateError, "formal training is not authorized"):
                verify_launch(path, hashlib.sha256(raw).hexdigest(), "formal", Path(name) / "absent")


    def test_user_owned_budget_needs_caps_and_explicit_formal_start(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            record = root / "budget-user-owned.json"
            record.write_text(json.dumps({"authorization": "USER_OWNED", "owner": "user",
                                          "agent_verifies_amounts": False,
                                          "formal_start_requires_explicit_user_command": True}))
            budget = {"authorization": "USER_OWNED", "protocol_sha256": "a" * 64,
                      "user_instruction_record": {"path": record.name, "sha256": hashlib.sha256(record.read_bytes()).hexdigest()},
                      "max_invocation_seconds": {"smoke10": 900}, "formal_start_authorized": False}
            self.assertEqual(_budget_limit(budget, "smoke10", "a" * 64, root), 900)
            with self.assertRaisesRegex(GateError, "acceptance only"):
                _budget_limit(budget, "formal", "a" * 64, root)
            budget["formal_start_authorized"] = True
            budget["max_invocation_seconds"]["formal"] = 3600
            self.assertEqual(_budget_limit(budget, "formal", "a" * 64, root), 3600)
            with self.assertRaisesRegex(GateError, "not bound"):
                _budget_limit(budget, "formal", "b" * 64, root)
            with self.assertRaisesRegex(GateError, "no authorized GPU time"):
                _budget_limit({**budget, "max_invocation_seconds": {}}, "smoke10", "a" * 64, root)

    def test_budget_does_not_refill_on_restart(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "allocations"
            reserve(path, "formal", 10, 6, "a" * 64)
            with self.assertRaisesRegex(GateError, "cumulative time reservation"):
                reserve(path, "formal", 10, 5, "a" * 64)
            reserve(path, "formal", 10, 4, "a" * 64)
            with self.assertRaisesRegex(GateError, "ledger is inconsistent"):
                reserve(path, "formal", 20, 1, "b" * 64)

    def test_external_copy_must_be_read_back_and_acknowledged(self):
        payload = b"synthetic receipt probe"
        expected = hashlib.sha256(payload).hexdigest()
        progress = CheckpointProgress(0, TokenCounts(0, 0, 0, 0))
        raw_receipt = json.dumps({"format": "cra-formal-checkpoint-v1", "progress": {"step": 0},
                                  "binding": {"arm": "T0"}, "payload_sha256": expected}).encode()

        class FakeSSH:
            def run(self, args, output=None):
                if args[-1].endswith("receipt.json"):
                    return raw_receipt
                output.write(payload)

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            scope = "test.formal.T0"
            self.assertEqual(pull_checkpoint(FakeSSH(), PurePosixPath("/approved"), root, scope, progress.name), expected)
            with self.assertRaisesRegex(GateError, "independent mirror"):
                require_offhost_ack(root / scope, progress, expected, scope, time.monotonic())
            (root / scope / progress.name / "offhost.json").write_text(json.dumps({
                "step": progress.name, "sha256": expected, "scope": scope, "independent_copy_verified": True,
            }))
            require_offhost_ack(root / scope, progress, expected, scope, time.monotonic())
            (root / scope / progress.name / "state.pt").write_bytes(b"damaged")
            with self.assertRaisesRegex(GateError, "checkpoint conflicts"):
                pull_checkpoint(FakeSSH(), PurePosixPath("/approved"), root, scope, progress.name)

    def test_duplicate_and_nonfinite_json_fail(self):
        for value in (b'{"gate":1,"gate":2}', b'{"seconds":NaN}'):
            with self.assertRaises(GateError):
                object_json(value)


if __name__ == "__main__":
    unittest.main()
