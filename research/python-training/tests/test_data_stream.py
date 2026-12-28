"""Packed sampler determinism, packing semantics and cursor replay."""

from __future__ import annotations

import unittest

import torch

from cra_training.data import (
    DataError,
    PackedStream,
    Packing,
    SyntheticTokenizer,
    TokenizerManifest,
    batch_tensors,
    supervised_token_count,
    supervised_token_count_packed,
)
from cra_training.model import causal_targets, causal_targets_packed


def make_stream(seed: int = 42) -> PackedStream:
    documents = [
        [1, 2, 3],
        [4, 5],
        [6, 7, 8, 9],
        [10, 11, 12, 13, 14],
        [15, 16, 17, 18, 19, 20],
    ]
    return PackedStream(documents, Packing(context=4, rows_per_batch=2, vocab=32), seed)


class PackedStreamTest(unittest.TestCase):
    def test_row_shape_and_segments(self):
        stream = make_stream()
        batch = stream.next_batch()
        self.assertIsNotNone(batch)
        assert batch is not None
        self.assertEqual(len(batch), 2)
        for row in batch:
            self.assertEqual(len(row), 4)
            tokens = [token for token, _ in row]
            segments = [segment for _, segment in row]
            observed = [segment for token, segment in zip(tokens, segments) if token is not None]
            self.assertEqual(observed, sorted(observed))
            for index in range(1, len(segments)):
                if segments[index] >= 0 and segments[index - 1] >= 0:
                    self.assertGreaterEqual(segments[index], segments[index - 1])
        token_count = sum(1 for token, _ in batch[0] if token is not None)
        self.assertLessEqual(token_count, 4)

    def test_replay_is_identical_from_scratch(self):
        first = [row for row in make_stream().rows(limit=6)]
        second = [row for row in make_stream().rows(limit=6)]
        self.assertEqual(first, second)

    def test_seed_changes_order(self):
        a = [row for row in make_stream(1).rows(limit=6)]
        b = [row for row in make_stream(2).rows(limit=6)]
        self.assertNotEqual(a, b)

    def test_cursor_restore_continues_identically(self):
        stream = make_stream()
        prefix = [stream.next_batch() for _ in range(2)]
        checkpoint = stream.checkpoint()
        tail = [stream.next_batch() for _ in range(3)]
        replay = make_stream()
        replay.restore(checkpoint)
        self.assertEqual(tail, [replay.next_batch() for _ in range(3)])
        self.assertEqual(prefix[0], [row for row in make_stream().rows(limit=2)])

    def test_cursor_rejects_tampering(self):
        stream = make_stream()
        stream.next_batch()
        checkpoint = stream.checkpoint()
        broken = type(checkpoint)(
            input_sha256=checkpoint.input_sha256,
            document=checkpoint.document + 1,
            offset=checkpoint.offset,
            cursor_sha256=checkpoint.cursor_sha256,
        )
        with self.assertRaises(DataError):
            make_stream().restore(broken)
        other = make_stream(7)
        with self.assertRaises(DataError):
            other.restore(checkpoint)

    def test_stream_hash_sensitive_to_content(self):
        a = make_stream().input_sha256
        b = make_stream(seed=43).input_sha256
        self.assertNotEqual(a, b)
        documents = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19, 21]]
        c = PackedStream(documents, Packing(context=4, rows_per_batch=2, vocab=32), 42)
        self.assertNotEqual(a, c.input_sha256)

    def test_batch_tensors_and_supervision(self):
        stream = make_stream()
        rows = stream.next_batch()
        assert rows is not None
        tokens, segments = batch_tensors(rows)
        self.assertEqual(tokens.shape, segments.shape)
        self.assertEqual(segments.dtype, torch.int64)
        self.assertTrue(bool((segments >= -1).all()))
        supervised = supervised_token_count(segments)
        expected = sum(
            1
            for sample in range(segments.shape[0])
            for index in range(segments.shape[1])
            if int(segments[sample, index]) >= 0
            and any(
                int(segments[sample, later]) == int(segments[sample, index])
                for later in range(index + 1, segments.shape[1])
            )
        )
        self.assertEqual(supervised, expected)


class PackedTargetsTest(unittest.TestCase):
    def test_vectorized_packed_targets_match_generic(self):
        stream = make_stream()
        for _ in range(2):
            rows = stream.next_batch()
            assert rows is not None
            tokens, segments = batch_tensors(rows)
            generic = causal_targets(tokens, segments)
            packed = causal_targets_packed(tokens, segments)
            self.assertTrue(torch.equal(generic, packed))
            self.assertEqual(
                supervised_token_count(segments),
                supervised_token_count_packed(segments),
            )


class TokenizerContractTest(unittest.TestCase):
    def test_synthetic_tokenizer_roundtrip(self):
        tokenizer = SyntheticTokenizer()
        text = "1+1=2"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertFalse(tokenizer.formal)

    def test_unfrozen_manifest_rejected(self):
        with self.assertRaises(DataError):
            TokenizerManifest.from_json(
                {
                    "name": "x",
                    "version": "1",
                    "vocab_size": 8192,
                    "sha256": "0" * 64,
                    "frozen": False,
                    "fit_sources": ["train"],
                }
            );


if __name__ == "__main__":
    unittest.main()
