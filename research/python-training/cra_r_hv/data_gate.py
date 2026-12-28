"""Exploratory HV data gate for CRA-R/0.1.

HV v1 is formally BLOCKED (D06 PARTIAL, zero admitted rows).  This module does
not change that gate.  It accepts the candidate HV token streams only when a
separate, explicit exploratory authorization file is present, hash-bound to the
gate and to the frozen tokenizer, and it refuses every sealed/blind split.
"""

from __future__ import annotations

import hashlib
import json
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HV_GATE_SCHEMA = "cra-hv-data-gate-v1"
HV_STREAM_SCHEMA = "cra-hv-stream-v1"
AUTH_SCHEMA = "cra-hv-exploratory-authorization-v1"
AUTH_STATUS = "AUTHORIZED_FOR_EXPLORATORY_TRAINING"
TOKENIZER_MANIFEST = "experiments/manifests/tokenizer_manifest.json"

#: Splits usable for exploration.  ``blind`` is deliberately absent.
TRAIN_SPLIT = "hv-compact"
EVAL_SPLITS = (
    "dev-iid",
    "dev-ood-composition",
    "dev-ood-depth",
    "dev-ood-distractor",
    "dev-ood-expression",
    "dev-ood-multipath",
    "dev-ood-numeric",
    "dev-ood-relation",
    "dev-ood-template",
)
RESEARCH_SPLITS = (
    "research-composition",
    "research-depth",
    "research-distractor",
    "research-expression",
    "research-multipath",
    "research-numeric",
    "research-relation",
    "research-template",
)
ALLOWED_SPLITS = (TRAIN_SPLIT, *EVAL_SPLITS, *RESEARCH_SPLITS)


class HvDataError(RuntimeError):
    """The exploratory data gate refused the requested stream."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _object(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise HvDataError(f"cannot read {path}") from exc
    if not isinstance(raw, dict):
        raise HvDataError(f"{path} is not a JSON object")
    return raw


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise HvDataError(f"{label}: invalid sha256")
    actual = sha256_file(path)
    if actual != expected:
        raise HvDataError(f"{label}: sha256 mismatch ({actual} != {expected})")


def _tokenizer(root: Path) -> tuple[dict[str, int], int, int]:
    manifest = _object(root / TOKENIZER_MANIFEST)
    selected = manifest.get("selected_tokenizer")
    if not isinstance(selected, dict):
        raise HvDataError("tokenizer manifest has no frozen selection")
    if selected.get("actual_vocab_size") != 8192 or selected.get("context") != 1024:
        raise HvDataError("tokenizer vocabulary/context contract mismatch")
    special = selected.get("special_token_ids")
    if special != {"bos": 0, "eos": 1, "pad": 2}:
        raise HvDataError("special token ids differ from the frozen contract")
    path = root / str(selected.get("path", ""))
    if not path.is_file():
        raise HvDataError("frozen tokenizer file is missing")
    _verify_hash(path, str(selected.get("sha256")), "frozen tokenizer")
    return special, 8192, 1024


def _verify_authorization(path: Path, gate_sha: str, tokenizer_sha: str,
                          auth_sha: str | None) -> dict[str, Any]:
    if auth_sha is not None:
        _verify_hash(path, auth_sha, "exploratory authorization")
    auth = _object(path)
    if auth.get("schema") != AUTH_SCHEMA:
        raise HvDataError("exploratory authorization schema mismatch")
    if auth.get("status") != AUTH_STATUS or auth.get("authorized_by_user") is not True:
        raise HvDataError("no explicit exploratory training authorization")
    if auth.get("data_gate_sha256") != gate_sha:
        raise HvDataError("authorization is bound to a different HV gate")
    if auth.get("tokenizer_sha256") != tokenizer_sha:
        raise HvDataError("authorization is bound to a different tokenizer")
    if auth.get("train_split") != TRAIN_SPLIT:
        raise HvDataError("authorization does not cover the HV-COMPACT training split")
    allowed = tuple(auth.get("allowed_splits", ()))
    if not set(allowed) <= set(ALLOWED_SPLITS) or TRAIN_SPLIT not in allowed:
        raise HvDataError("authorization covers an unknown or sealed split")
    budget = auth.get("max_train_corpus_tokens")
    if type(budget) is not int or budget < 1:
        raise HvDataError("authorization must state a positive training token budget")
    return auth


@dataclass(frozen=True)
class HvSplit:
    name: str
    documents: tuple[array, ...]
    corpus_tokens: int
    manifest_sha256: str


@dataclass(frozen=True)
class ExploratoryHvData:
    gate_sha256: str
    authorization_sha256: str
    tokenizer_sha256: str
    context: int
    vocab: int
    special: dict[str, int]
    splits: dict[str, HvSplit]

    def documents(self, split: str) -> list[array]:
        if split not in self.splits:
            raise HvDataError(f"split {split!r} was not verified")
        return list(self.splits[split].documents)


def _load_split(root: Path, tokenized: Path, name: str, tokenizer_sha: str,
                context: int, vocab: int, special: dict[str, int]) -> HvSplit:
    manifest_path = tokenized / name / "stream-manifest.json"
    manifest = _object(manifest_path)
    if manifest.get("schema") != HV_STREAM_SCHEMA:
        raise HvDataError(f"{name}: stream schema mismatch")
    if manifest.get("tokenizer_sha256") != tokenizer_sha:
        raise HvDataError(f"{name}: tokenizer binding mismatch")
    if manifest.get("context") != context:
        raise HvDataError(f"{name}: context mismatch")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise HvDataError(f"{name}: no shards")
    documents: list[array] = []
    seen: set[str] = set()
    for shard in shards:
        relative = shard.get("path")
        if not isinstance(relative, str) or not relative or Path(relative).name != relative:
            raise HvDataError(f"{name}: invalid shard path")
        path = tokenized / name / relative
        _verify_hash(path, str(shard.get("sha256")), f"{name}/{relative}")
        rows = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if set(row) != {"id", "tokens"} or not isinstance(row["id"], str):
                    raise HvDataError(f"{name}: invalid row schema")
                if row["id"] in seen:
                    raise HvDataError(f"{name}: duplicate id")
                seen.add(row["id"])
                tokens = row["tokens"]
                if not isinstance(tokens, list) or not tokens:
                    raise HvDataError(f"{name}: empty token row")
                if len(tokens) > context:
                    raise HvDataError(f"{name}: document exceeds context")
                if tokens[0] != special["bos"] or tokens[-1] != special["eos"]:
                    raise HvDataError(f"{name}: BOS/EOS contract violated")
                if any(type(token) is not int or not 0 <= token < vocab for token in tokens):
                    raise HvDataError(f"{name}: token id outside vocabulary")
                documents.append(array("H", tokens))
                rows += 1
        if rows != shard.get("rows"):
            raise HvDataError(f"{name}/{relative}: row count mismatch")
    corpus = sum(len(document) for document in documents)
    if len(documents) != manifest.get("documents") or corpus != manifest.get("corpus_tokens"):
        raise HvDataError(f"{name}: document or token count mismatch")
    return HvSplit(name, tuple(documents), corpus, sha256_file(manifest_path))


def verify(root: Path, gate: Path, gate_sha: str, authorization: Path,
           authorization_sha: str | None = None) -> ExploratoryHvData:
    """Verify the candidate gate, the explicit exploratory authorization and
    every requested token stream.  Raises :class:`HvDataError` on any gap."""

    root = root.resolve(strict=True)
    _verify_hash(gate, gate_sha, "HV gate")
    payload = _object(gate)
    if payload.get("schema") != HV_GATE_SCHEMA:
        raise HvDataError("HV gate schema mismatch")
    if payload.get("gate_status") != "BLOCKED" or payload.get("corpus_admitted") is not False:
        raise HvDataError("HV gate is not the expected blocked candidate gate")
    special, vocab, context = _tokenizer(root)
    tokenizer_manifest = _object(root / TOKENIZER_MANIFEST)
    tokenizer_sha = tokenizer_manifest["selected_tokenizer"]["sha256"]
    auth = _verify_authorization(authorization, gate_sha, tokenizer_sha, authorization_sha)
    splits: dict[str, HvSplit] = {}
    tokenized = root / "experiments/data-specialist/cra-math-hv-v1/tokenized"
    allowed = tuple(auth["allowed_splits"])
    for name in allowed:
        if name not in ALLOWED_SPLITS:
            raise HvDataError(f"split {name!r} is not allowed for exploration")
        # blind is neither in ALLOWED_SPLITS nor on disk; refuse explicitly.
        if name.startswith("blind"):
            raise HvDataError("the sealed blind split cannot be opened")
        splits[name] = _load_split(root, tokenized, name, tokenizer_sha, context, vocab, special)
    train = splits[TRAIN_SPLIT]
    if train.corpus_tokens > int(auth["max_train_corpus_tokens"]):
        raise HvDataError("training split exceeds the authorized exploratory budget")
    if train.corpus_tokens > payload.get("unique_corpus_token_count", 0):
        raise HvDataError("training split exceeds the candidate corpus")
    for required in (TRAIN_SPLIT, *EVAL_SPLITS):
        if required not in splits:
            raise HvDataError(f"authorization must cover {required}")
    return ExploratoryHvData(
        gate_sha256=gate_sha,
        authorization_sha256=sha256_file(authorization),
        tokenizer_sha256=tokenizer_sha,
        context=context,
        vocab=vocab,
        special=special,
        splits=splits,
    )
