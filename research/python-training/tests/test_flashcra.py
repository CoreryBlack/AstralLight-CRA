"""FlashCRA operator tests independent of the decoder's selection implementation."""

from __future__ import annotations

import itertools
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "requires the FlashCRA CUDA fixture")
class FlashOperators(unittest.TestCase):
    def test_exact_keys_against_scalar_total_order(self):
        from cra_training.flashcra_triton import select_scores

        # A tied group straddles the 128-wide selector tile boundary. The
        # trailing storage stride is deliberately noncontiguous.
        rows, cols, begin = 3, 260, 255
        data = torch.full((1, rows, 2, 3, cols * 2), -11.0)[..., ::2]
        data[..., 5] = float("inf")
        data[..., 6] = float("-inf")
        data[..., 127] = -0.0
        data[..., 128] = 0.0
        data[..., 249] = 1.0
        data[..., 250] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
        starts = torch.zeros((1, cols), dtype=torch.long)
        starts[:, 256:] = 256
        start_col = starts[:, begin:begin + rows]
        score_gpu = torch.empty((*data.shape[:-1], cols * 2), device="cuda")[..., ::2]
        score_gpu.copy_(data)
        idx, valid = select_scores(score_gpu, starts.cuda(), begin, 8)
        for q, h, s in itertools.product(range(rows), range(2), range(3)):
            lo = int(start_col[0, q])
            best = sorted(range(lo, q + begin + 1), key=lambda i: (-float(data[0, q, h, s, i]), i))[:8]
            n = len(best)
            self.assertEqual(idx[0, q, h, s].tolist(), best + [0] * (8 - n))
            self.assertEqual(valid[0, q, h, s].tolist(), [True] * n + [False] * (8 - n))

    def test_tiled_scores_against_independent_scalar_reference(self):
        from cra_training.flashcra_triton import tiled_endpoint

        shape = (2, 137, 2, 32)
        torch.manual_seed(9)
        endpoint = torch.randint(-3, 4, shape).float()
        query = torch.randint(-3, 4, (2, 3, 2, 3, 32)).float()
        starts = torch.zeros((2, 137), dtype=torch.long)
        starts[1, 134:] = 134
        begin = 133
        idx, valid = tiled_endpoint(endpoint.cuda(), query.cuda(), starts.cuda(), begin, 8)
        for b, q, h, s in itertools.product(range(2), range(3), range(2), range(3)):
            lo = int(starts[b, begin + q])
            score = [sum(float(x) * float(y) for x, y in zip(endpoint[b, j, h], query[b, q, h, s]))
                     for j in range(lo, begin + q + 1)]
            best = sorted(range(len(score)), key=lambda i: (-score[i], i))[:8]
            n = len(best)
            self.assertEqual(idx[b, q, h, s].tolist(), [j + lo for j in best] + [0] * (8 - n))
            self.assertEqual(valid[b, q, h, s].tolist(), [True] * n + [False] * (8 - n))

    def test_position_vjp_against_fp64_directional_difference(self):
        from cra_training.flashcra import FlashBackend

        generator = torch.Generator().manual_seed(314)
        query = torch.randn((1, 3, 2, 3, 8), generator=generator)
        key = torch.randn((1, 13, 2, 8), generator=generator)
        values = torch.randn((1, 2, 13, 8), generator=generator)
        directions = [torch.randn(x.shape, generator=generator) * 0.1 for x in (query, key, values)]
        up = torch.randn(query.shape, generator=generator) * 0.1
        mask = torch.arange(13)[None, None, :] <= torch.tensor([1, 8, 12])[None, :, None]
        gpu = [x.cuda().requires_grad_(True) for x in (query, key, values)]
        backend = FlashBackend("fp32", "split-vjp")
        grads = torch.autograd.grad(backend.position_read(*gpu, mask.cuda()), gpu, up.cuda())
        got = sum(float((grad.cpu().double() * direction).sum()) for grad, direction in zip(grads, directions))

        def independent_float64(q, k, v):
            result = torch.empty_like(q)
            for row, head, slot in itertools.product(range(3), range(2), range(3)):
                take = mask[0, row]
                score = k[0, take, head] @ q[0, row, head, slot] / 8 ** 0.5
                result[0, row, head, slot] = score.softmax(0) @ v[0, head, take]
            return float((result * up).sum())

        eps = 2 ** -14
        up_inputs = [x.double() + eps * d.double() for x, d in zip((query, key, values), directions)]
        down_inputs = [x.double() - eps * d.double() for x, d in zip((query, key, values), directions)]
        expect = (independent_float64(*up_inputs) - independent_float64(*down_inputs)) / (2 * eps)
        self.assertAlmostEqual(got, expect, delta=2e-5)

    def test_pairs_exhaustive_small_rank_orders(self):
        from cra_training.flashcra_triton import ordered_pairs

        perms = list(itertools.permutations(range(4)))
        cases = list(itertools.product(perms, perms, range(5), range(5)))
        order = sorted(itertools.product(range(4), repeat=2), key=lambda p: (sum(p), p[0]))
        ranks_l, ranks_r = torch.tensor(order, device="cuda").T.contiguous()
        left = torch.tensor([row[0] for row in cases], device="cuda")
        right = torch.tensor([row[1] for row in cases], device="cuda")
        counts = torch.tensor([row[2:] for row in cases], device="cuda")
        mask = torch.arange(4, device="cuda")[None, None, :] < counts[..., None]
        lcount, rcount, _, valid, lout, rout = ordered_pairs(
            left, right, mask[:, 0].contiguous(), mask[:, 1].contiguous(), ranks_l, ranks_r, 5,
        )
        self.assertEqual(torch.stack((lcount, rcount), 1).tolist(), [list(row[2:]) for row in cases])
        actual = torch.stack((valid.to(torch.long), lout, rout), dim=-1).tolist()
        expected = []
        for l, r, lc, rc in cases:
            pairs = [[1, l[i], r[j]] for i, j in order if i < lc and j < rc and l[i] != r[j]][:5]
            expected.append(pairs + [[0, 0, 0]] * (5 - len(pairs)))
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
