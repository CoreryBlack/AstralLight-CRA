"""Verify an explicit data-team handoff; do not read held-out payloads."""

from __future__ import annotations

import hashlib
import json
import re
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DIGEST = re.compile(r"[0-9a-f]{64}")
PACKING = "packed-single-pass-v1"
SUPERVISION = "within-document-next-token-v1"


class GateError(RuntimeError):
    pass


def object_json(raw: bytes) -> dict[str, Any]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise GateError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise GateError(f"nonfinite JSON constant: {value}")

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise GateError("expected a JSON object")
    return value


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require_digest(value: Any) -> str:
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise GateError("expected lowercase SHA-256")
    return value


def checked_artifact(root: Path, reference: dict[str, Any]) -> tuple[Path, str]:
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise GateError("artifact reference requires path and sha256")
    relative = Path(reference["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise GateError("artifact path must stay within the handoff root")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise GateError("artifact is not a file within the handoff root")
    return path, require_digest(reference["sha256"])


def read_artifact(root: Path, reference: dict[str, Any]) -> bytes:
    path, expected = checked_artifact(root, reference)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise GateError(f"artifact hash mismatch: {path.name}")
    return raw


@dataclass(frozen=True)
class VerifiedData:
    root: Path
    manifest_sha256: str
    tokenizer_sha256: str
    admitted_rows: int
    actual_vocab_size: int
    context: int
    train: tuple[dict[str, Any], ...]
    validation: tuple[dict[str, Any], ...]

    def documents(self, split: str, ids: set[str] | None = None) -> list[array]:
        if split not in {"train", "validation"}:
            raise GateError("runner may only open train and development validation")
        shards = self.train if split == "train" else self.validation
        documents = []
        ids = set() if ids is None else ids
        for reference in shards:
            path, expected = checked_artifact(self.root, reference)
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for row in handle:
                    digest.update(row)
                    record = object_json(row)
                    tokens, identity = record.get("tokens"), record.get("id")
                    if not isinstance(identity, str) or not identity or identity in ids:
                        raise GateError(f"missing or duplicate {split} document identity")
                    if not isinstance(tokens, list) or len(tokens) < 2 or any(
                        type(token) is not int or not 0 <= token < self.actual_vocab_size for token in tokens
                    ):
                        raise GateError(f"invalid {split} token document")
                    ids.add(identity)
                    documents.append(array("H", tokens))
            if digest.hexdigest() != expected:
                raise GateError(f"artifact hash mismatch: {path.name}")
        if not documents or (split == "train" and len(documents) != self.admitted_rows):
            raise GateError(f"{split} document count does not match the handoff")
        return documents


def verify_handoff(path: Path, expected_sha256: str, *, vocab: int, context: int) -> VerifiedData:
    path = path.resolve(strict=True)
    root = path.parent
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != require_digest(expected_sha256):
        raise GateError("data-gate-status.json hash mismatch")
    gate = object_json(raw)
    if gate.get("gate_schema_version") != 1 or gate.get("gate_status") != "DATA_READY":
        raise GateError("no compatible DATA_READY release")
    rows = gate.get("admitted_example_count")
    if gate.get("corpus_admitted") is not True or type(rows) is not int or rows < 1:
        raise GateError("zero formally admitted training rows")
    if (gate.get("actual_vocab_size"), gate.get("context_length"), gate.get("packing_policy"), gate.get("supervised_token_counting_policy")) != (
        vocab, context, {"status": "FROZEN", "id": PACKING}, {"status": "FROZEN", "id": SUPERVISION},
    ):
        raise GateError("vocabulary, context, packing or supervision mismatch")
    ids = gate.get("special_token_ids")
    if (not isinstance(ids, dict) or set(ids) != {"bos", "eos", "pad"}
            or any(type(value) is not int or not 0 <= value < vocab for value in ids.values())
            or len(set(ids.values())) != len(ids)):
        raise GateError("invalid special-token IDs")
    release = gate["release_artifacts"]

    # Verify only the metadata receipts for the held-out banks, never their payloads.
    train_hash = require_digest(gate["train_manifest_hash"])
    for key in ("license_audit", "math_audit", "exam_exclusion_receipt", "sealed_evaluation_receipt", "formal_admission_receipt"):
        report = object_json(read_artifact(root, release[key]))
        if report.get("status") != "PASS" or report.get("kind") != key or report.get("train_manifest_sha256") != train_hash:
            raise GateError(f"not a passing {key} receipt bound to training")
        if key == "exam_exclusion_receipt" and report.get("exclusion_index_sha256") != require_digest(gate["exclusion_index_hash"]):
            raise GateError("exam exclusion receipt mismatch")
        if key == "sealed_evaluation_receipt" and report.get("blind_manifest_sha256") != require_digest(gate["blind_test_manifest_hash"]):
            raise GateError("sealed assessment receipt mismatch")
    source = object_json(read_artifact(root, release["train_manifest"]))
    if (release["train_manifest"]["sha256"] != train_hash or source.get("formal_training_ready") is not True
            or source.get("admitted_training_rows") != rows):
        raise GateError("train manifest does not admit the declared rows")
    tokenizer_path, tokenizer_hash = checked_artifact(root, release["tokenizer"])
    tokenizer_bytes = tokenizer_path.read_bytes()
    if tokenizer_hash != require_digest(gate["tokenizer_hash"]) or hashlib.sha256(tokenizer_bytes).hexdigest() != tokenizer_hash:
        raise GateError("tokenizer hash mismatch")
    tokenizer = object_json(read_artifact(root, release["tokenizer_manifest"]))
    require_digest(tokenizer.get("fit_input_sha256"))
    require_digest(tokenizer.get("split_index_sha256"))
    if (
        tokenizer.get("frozen") is not True or tokenizer.get("fit_split") != "train"
        or tokenizer.get("train_manifest_sha256") != train_hash
        or tokenizer.get("sha256") != tokenizer_hash or tokenizer.get("actual_vocab_size") != vocab
        or tokenizer.get("special_token_ids") != ids
    ):
        raise GateError("tokenizer is not bound to this training-only release")
    payload = object_json(tokenizer_bytes)
    model_vocab = payload["model"]["vocab"]
    added = {token["content"]: token["id"] for token in payload.get("added_tokens", [])}
    actual = set(model_vocab.values()) | set(added.values())
    if actual != set(range(vocab)) or not set(ids.values()) <= set(added.values()):
        raise GateError("actual BPE vocabulary or special-token inventory differs")
    streams = object_json(read_artifact(root, release["tokenized_streams"]))
    if (
        streams.get("train_manifest_sha256") != train_hash
        or streams.get("tokenizer_sha256") != tokenizer_hash
        or streams.get("context") != context or streams.get("packing") != PACKING
        or streams.get("validation_manifest_sha256") != require_digest(gate["development_manifest_hash"])
    ):
        raise GateError("tokenized streams do not bind the approved training release")
    train, validation = streams.get("train"), streams.get("validation")
    if not isinstance(train, list) or not train or not isinstance(validation, list) or not validation:
        raise GateError("released train and validation shards required")
    paths, digests = set(), set()
    for reference in (*train, *validation):
        shard, digest = checked_artifact(root, reference)
        if shard in paths or digest in digests:
            raise GateError("duplicate shard path or content across the release")
        paths.add(shard)
        digests.add(digest)
    return VerifiedData(root, train_hash, tokenizer_hash, rows, vocab, context, tuple(train), tuple(validation))
