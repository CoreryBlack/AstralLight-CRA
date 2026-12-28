"""Deterministic packed data stream, batch tensors and tokenizer contract.

``PackedStream`` reproduces ``crates/cra-models/src/packing.rs`` exactly: the
same SplitMix64 shuffle, the same hash domains, the same one-token replay at a
context cut, and the same cursor checkpoint identity.  A Rust and Python run can
therefore share one frozen tokenized corpus and data order.

The tokenizer contract is fail-closed: formal training may only consume a
tokenizer whose manifest is marked frozen and whose vocabulary size and SHA-256
match the model.  Synthetic fixtures use an explicitly non-formal tokenizer.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Protocol

import torch

MASK64 = (1 << 64) - 1
STREAM_DOMAIN = b"cra-packed-single-pass-v1\0"
CURSOR_DOMAIN = b"cra-packed-cursor-v1\0"


class DataError(RuntimeError):
    pass


def next_random(state: int) -> tuple[int, int]:
    """SplitMix64 step used by the Rust sampler."""

    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def _u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _stream_sha256(documents: list[list[int]], packing: "Packing", seed: int) -> bytes:
    digest = hashlib.sha256()
    digest.update(STREAM_DOMAIN)
    digest.update(_u64(seed & MASK64))
    for size in (packing.context, packing.rows_per_batch, packing.vocab, len(documents)):
        digest.update(_u64(size))
    for document in documents:
        digest.update(_u64(len(document)))
        for token in document:
            digest.update(_u64(token))
    return digest.digest()


def _cursor_sha256(input_sha256: bytes, document: int, offset: int) -> bytes:
    digest = hashlib.sha256()
    digest.update(CURSOR_DOMAIN)
    digest.update(input_sha256)
    digest.update(_u64(document))
    digest.update(_u64(offset))
    return digest.digest()


@dataclass(frozen=True)
class Packing:
    context: int
    rows_per_batch: int
    vocab: int

    def validate(self) -> None:
        if not 2 <= self.context <= 1024:
            raise DataError("context must be in 2..=1024")
        if not 1 <= self.rows_per_batch <= 1024:
            raise DataError("rows_per_batch must be in 1..=1024")
        if not 2 <= self.vocab <= 32768:
            raise DataError("vocab must be in 2..=32768")


@dataclass(frozen=True)
class StreamCheckpoint:
    input_sha256: bytes
    document: int
    offset: int
    cursor_sha256: bytes

    def to_json(self) -> dict[str, Any]:
        return {
            "input_sha256": self.input_sha256.hex(),
            "document": self.document,
            "offset": self.offset,
            "cursor_sha256": self.cursor_sha256.hex(),
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "StreamCheckpoint":
        return cls(
            input_sha256=bytes.fromhex(raw["input_sha256"]),
            document=int(raw["document"]),
            offset=int(raw["offset"]),
            cursor_sha256=bytes.fromhex(raw["cursor_sha256"]),
        )


class PackedStream:
    """Single deterministic pass over already-tokenized documents."""

    def __init__(self, documents: list[list[int]], packing: Packing, seed: int):
        packing.validate()
        if not documents:
            raise DataError("no documents")
        for document in documents:
            if len(document) < 2:
                raise DataError("documents need at least two tokens")
            if any(token < 0 or token >= packing.vocab for token in document):
                raise DataError("token index outside vocabulary")
        self.documents = documents
        self.packing = packing
        self.input_sha256 = _stream_sha256(documents, packing, seed)
        order = list(range(len(documents)))
        state = seed & MASK64
        for end in range(len(order) - 1, 0, -1):
            bound = end + 1
            threshold = ((-bound) & MASK64) % bound
            while True:
                state, value = next_random(state)
                if value >= threshold:
                    break
            index = value % bound
            order[end], order[index] = order[index], order[end]
        self.order = order
        self.document = 0
        self.offset = 0

    # -- cursor -----------------------------------------------------------
    def checkpoint(self) -> StreamCheckpoint:
        return StreamCheckpoint(
            input_sha256=self.input_sha256,
            document=self.document,
            offset=self.offset,
            cursor_sha256=_cursor_sha256(
                self.input_sha256, self.document, self.offset
            ),
        )

    def restore(self, checkpoint: StreamCheckpoint) -> None:
        if checkpoint.input_sha256 != self.input_sha256:
            raise DataError("packed stream input hash mismatch")
        if checkpoint.cursor_sha256 != _cursor_sha256(
            self.input_sha256, checkpoint.document, checkpoint.offset
        ):
            raise DataError("packed stream cursor hash mismatch")
        if checkpoint.document < len(self.order):
            document = self.documents[self.order[checkpoint.document]]
            valid = checkpoint.offset < len(document) - 1
        else:
            valid = checkpoint.document == len(self.order) and checkpoint.offset == 0
        if not valid:
            raise DataError("packed stream cursor position")
        self.document = checkpoint.document
        self.offset = checkpoint.offset

    # -- rows -------------------------------------------------------------
    def next_batch(self) -> list[list[int | None]] | None:
        if self.document == len(self.order):
            return None
        batch: list[list[int | None]] = []
        while len(batch) < self.packing.rows_per_batch and self.document < len(self.order):
            batch.append(self._next_row())
        return batch

    def _next_row(self) -> list[int | None]:
        context = self.packing.context
        row: list[int] = []
        segments: list[int] = []
        segment = 0
        while context - len(row) >= 2 and self.document < len(self.order):
            document = self.documents[self.order[self.document]]
            end = self.offset + min(len(document) - self.offset, context - len(row))
            chunk = document[self.offset : end]
            row.extend(chunk)
            segments.extend([segment] * len(chunk))
            if end == len(document):
                self.document += 1
                self.offset = 0
                segment += 1
            else:
                # Replay one token so every original edge is supervised once.
                self.offset = end - 1
                break
        padding = context - len(row)
        if padding:
            row.extend([None] * padding)
            segments.extend([-1] * padding)
        return list(zip(row, segments))  # type: ignore[list-item]

    def rows(self, limit: int | None = None) -> Iterator[list[tuple[int | None, int]]]:
        produced = 0
        while limit is None or produced < limit:
            batch = self.next_batch()
            if batch is None:
                return
            for row in batch:
                yield row  # type: ignore[misc]
                produced += 1


def batch_tensors(rows: list[list[tuple[int | None, int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert packed rows to ``(tokens, segments)`` with ``-1`` padding."""

    if not rows:
        raise DataError("empty batch")
    tokens = torch.tensor(
        [[token if token is not None else 0 for token, _ in row] for row in rows],
        dtype=torch.int64,
    )
    segments = torch.tensor(
        [[segment if token is not None else -1 for token, segment in row] for row in rows],
        dtype=torch.int64,
    )
    return tokens, segments


def supervised_token_count_packed(segments: torch.Tensor) -> int:
    """Vectorized supervised-token count for contiguous packed segments."""

    if segments.shape[1] <= 1:
        return 0
    same = (segments[:, 1:] == segments[:, :-1]) & (segments[:, 1:] >= 0)
    return int(same.sum())


def supervised_token_count(segments: torch.Tensor) -> int:
    """Tokens that own a next-token label inside their own segment."""

    count = 0
    for sample in range(segments.shape[0]):
        seen_last = set()
        for index in range(segments.shape[1] - 1, -1, -1):
            segment = int(segments[sample, index])
            if segment < 0:
                continue
            if segment in seen_last:
                count += 1
            seen_last.add(segment)
    return count


# ---------------------------------------------------------------------------
# tokenizer contract
# ---------------------------------------------------------------------------


TOKENIZER_MANIFEST_FIELDS = {"name", "version", "vocab_size", "sha256", "frozen", "fit_sources"}


class Tokenizer(Protocol):
    vocab_size: int
    sha256: str

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: Iterable[int]) -> str: ...


@dataclass(frozen=True)
class TokenizerManifest:
    name: str
    version: str
    vocab_size: int
    sha256: str
    frozen: bool
    fit_sources: tuple[str, ...]

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "TokenizerManifest":
        if set(raw) != TOKENIZER_MANIFEST_FIELDS:
            raise DataError("tokenizer manifest fields")
        manifest = cls(
            name=str(raw["name"]),
            version=str(raw["version"]),
            vocab_size=int(raw["vocab_size"]),
            sha256=str(raw["sha256"]),
            frozen=bool(raw["frozen"]),
            fit_sources=tuple(str(item) for item in raw["fit_sources"]),
        )
        if not manifest.frozen:
            raise DataError("tokenizer is not frozen")
        if len(manifest.sha256) != 64 or any(
            character not in "0123456789abcdef" for character in manifest.sha256
        ):
            raise DataError("tokenizer sha256 must be 64 lowercase hex characters")
        return manifest


@dataclass(frozen=True)
class SyntheticTokenizer:
    """Byte tokenizer for synthetic fixtures only; never a formal tokenizer."""

    vocab_size: int = 256
    sha256: str = hashlib.sha256(b"cra-synthetic-byte-tokenizer-v1").hexdigest()
    name: str = "synthetic-byte"
    version: str = "synthetic-v1"
    frozen: bool = False
    formal: bool = False

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: Iterable[int]) -> str:
        return bytes(int(token) for token in tokens).decode("utf-8", errors="replace")


def load_tokenizer_manifest(path: str | Path) -> TokenizerManifest:
    return TokenizerManifest.from_json(json.loads(Path(path).read_text()))
