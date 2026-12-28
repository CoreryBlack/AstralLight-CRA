"""Exact stable selection and segment-layout properties."""

from __future__ import annotations

import unittest

import torch

from cra_training.selection import segment_layout, stable_topk_desc


def brute_force(scores: list[float], valid: list[bool], k: int) -> list[int]:
    """Reference order: score descending, ordinal ascending; invalid excluded."""

    items = [(index, value) for index, (value, ok) in enumerate(zip(scores, valid)) if ok]
    items.sort(key=lambda item: (-item[1], item[0]))
    return [index for index, _ in items[:k]]


class StableSelection(unittest.TestCase):
    def test_matches_bruteforce_with_ties(self):
        generator = torch.Generator().manual_seed(7)
        for _ in range(50):
            length = int(torch.randint(1, 40, (1,), generator=generator))
            # Quantize to force many exact ties.
            scores = torch.randint(0, 4, (2, 3, length), generator=generator).float()
            valid = torch.rand((2, 3, length), generator=generator) > 0.25
            valid[..., 0] = True
            for k in (1, 2, 3, 8):
                indices, rank_valid = stable_topk_desc(scores, valid, k)
                self.assertEqual(indices.shape, (2, 3, k))
                for b in range(2):
                    for h in range(3):
                        expected = brute_force(
                            scores[b, h].tolist(), valid[b, h].tolist(), k
                        )
                        got = [
                            int(index)
                            for index, ok in zip(indices[b, h].tolist(), rank_valid[b, h].tolist())
                            if ok
                        ]
                        self.assertEqual(got, expected)

    def test_k_larger_than_length(self):
        scores = torch.tensor([[0.5, 0.5]])
        valid = torch.tensor([[True, True]])
        indices, rank_valid = stable_topk_desc(scores, valid, 5)
        self.assertEqual(indices.tolist(), [[0, 1, 0, 0, 0]])
        self.assertEqual(rank_valid.tolist(), [[True, True, False, False, False]])

    def test_all_invalid_prefix(self):
        scores = torch.tensor([[1.0, 2.0]])
        valid = torch.tensor([[False, False]])
        indices, rank_valid = stable_topk_desc(scores, valid, 2)
        self.assertEqual(rank_valid.tolist(), [[False, False]])


class SegmentLayoutTest(unittest.TestCase):
    def test_ordinals_and_prefix_starts(self):
        segments = torch.tensor(
            [[5, -1, 5, 6, 5], [3, 3, 3, -1, -1]], dtype=torch.int64
        )
        layout = segment_layout(segments)
        self.assertEqual(layout.ordinal[0].tolist(), [0, 0, 1, 2, 0])
        self.assertEqual(layout.start[0].tolist(), [0, 1, 1, 1, 4])
        # Every sorted prefix range contains exactly the same-segment rows that
        # precede the original row.
        for sample in range(2):
            for row in range(segments.shape[1]):
                sorted_row = int(layout.inverse[sample, row])
                if int(segments[sample, row]) < 0:
                    continue
                start = int(layout.start[sample, sorted_row])
                prefix = layout.order[sample, start : sorted_row + 1]
                expected = [
                    index
                    for index in range(segments.shape[1])
                    if 0 <= index and segments[sample, index] == segments[sample, row]
                    and index <= row
                ]
                self.assertEqual(sorted(prefix.tolist()), expected)

    def test_inverse_is_permutation(self):
        segments = torch.tensor([[1, 1, 2, 1, 2, 2]], dtype=torch.int64)
        layout = segment_layout(segments)
        gathered = torch.gather(layout.order, 1, layout.inverse)
        self.assertEqual(gathered.tolist(), [list(range(6))])


if __name__ == "__main__":
    unittest.main()
