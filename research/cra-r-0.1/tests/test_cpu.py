import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from cra_next.checkpoint import restore, save
from cra_next.diagnostics import interventions, read_metrics
from cra_next.head import CraHead, rope
from cra_next.lm import PrototypeLM, lm_loss, model_loss
from cra_next.objective import RelationObservation, relation_loss, training_loss
from cra_next.scalar import reference_head
from cra_next.selector import selected_logits, weighted_read

F64 = torch.float64


class CraReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        self.x = torch.randn(2, 7, 4, dtype=F64)
        self.docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1], [2, 2, 2, 2, 2, 3, 3]])

    def head(self, strength, **kwargs):
        values = dict(width=4, head=4, relation=3, state=3, slots=2, rounds=2,
                      shortlist=3, pair_cap=3)
        return CraHead(**(values | kwargs), strength=strength).double()

    def test_manual_read_and_direct_gradients(self):
        a = torch.tensor([math.log(2), 0.0, -3.0], dtype=F64, requires_grad=True)
        read = a.new_zeros(2)
        indices = torch.tensor([0, 1])
        values = a.new_tensor([[3.0, 0], [0, 3.0]])
        self.assertIs(selected_logits(read, a, indices, 0), read)
        out, prob = weighted_read(selected_logits(read, a, indices, 1), values)
        torch.testing.assert_close(out, a.new_tensor([2.0, 1.0]))
        torch.testing.assert_close(prob, a.new_tensor([2/3, 1/3]))
        torch.testing.assert_close(torch.autograd.grad(out[0], a)[0], a.new_tensor([2/3, -2/3, 0]))
        one, _ = weighted_read(selected_logits(read[:1], a, indices[:1], 1), values[:1])
        torch.testing.assert_close(torch.autograd.grad(one.sum(), a)[0], torch.zeros_like(a))

    def test_independent_scalar_f64_and_ledgers(self):
        for beta in (0.0, 0.25):
            head = self.head(beta)
            output, trace = head(self.x, self.docs, trace=True)
            p = {k: v.detach().tolist() for k, v in head.named_parameters()}
            for batch in range(2):
                expected, ledger = reference_head(p, self.x[batch].tolist(), self.docs[batch].tolist(),
                                                  rounds=2, shortlist=3, cap=3, strength=beta)
                torch.testing.assert_close(output[batch], output.new_tensor(expected), rtol=1e-12, atol=1e-12)
                self.assertEqual({key[1:]: row.selected for key, row in trace.items() if key[0] == batch}, ledger)
            self.assertEqual(sum(p.numel() for p in head.parameters()), 3*4*4 + 4*3 + 3*4 + 2*3 +
                             2*3*4 + 3*(4+3) + 4*(2*4+3) + (4+3)+1 + 3*(4+3+4)+3 + 3*4 + 3*4 + 3*3)

    def test_input_and_parameter_finite_differences(self):
        head = self.head(0.3)
        x = self.x[:1, :4].clone().requires_grad_()
        docs = self.docs[:1, :4]
        target = head(x, docs)[0][0, -1].square().sum()
        params = (head.left.weight, head.relation_query.weight, head.pool_state.weight)
        for tensor, grad in zip((x,) + params, torch.autograd.grad(target, (x,) + params), strict=True):
            direction = torch.randn_like(tensor)
            step = 1e-6
            original = tensor.detach().clone()
            with torch.no_grad():
                tensor.copy_(original + step * direction)
                plus, ledger_p = head(x, docs, trace=True)
                tensor.copy_(original - step * direction)
                minus, ledger_m = head(x, docs, trace=True)
                tensor.copy_(original)
            self.assertEqual([t.selected for t in ledger_p.values()], [t.selected for t in ledger_m.values()])
            finite = (plus[0, -1].square().sum() - minus[0, -1].square().sum()) / (2 * step)
            torch.testing.assert_close((grad * direction).sum(), finite, atol=1e-9, rtol=1e-5)

    def test_causality_document_batch_and_prefix(self):
        head = self.head(0.25)
        output, ledger = head(self.x, self.docs, trace=True)
        modified = self.x.clone()
        modified[1] *= -13.0
        modified[0, 3] *= -8.0
        got = head(modified, self.docs)[0]
        torch.testing.assert_close(got[0, :3], output[0, :3], atol=0, rtol=0)
        torch.testing.assert_close(got[0, 4:], output[0, 4:], atol=0, rtol=0)
        sliced = head(self.x[:1, :3], self.docs[:1, :3])[0]
        torch.testing.assert_close(sliced[0], output[0, :3])
        for (b, q, _, _), trace in ledger.items():
            for i, j in trace.pool:
                self.assertTrue(0 <= i <= q and 0 <= j <= q and i != j)
                self.assertEqual(self.docs[b, i], self.docs[b, q])
                self.assertEqual(self.docs[b, j], self.docs[b, q])
        x = self.x.clone().requires_grad_()
        grad = torch.autograd.grad(head(x, self.docs)[0][0, 2].sum(), x)[0]
        self.assertEqual(torch.count_nonzero(grad[0, 3:]), 0)
        self.assertEqual(torch.count_nonzero(grad[1]), 0)

    def test_empty_relations_attention_and_retention(self):
        head = self.head(0.25, slots=1, rounds=8, pair_cap=0)
        with torch.no_grad():
            head.delta.weight.zero_()
            head.state_query.weight.zero_()
        got, ledger = head(self.x, self.docs, trace=True)
        first, _ = head(self.x, self.docs, rounds=1, pair_enabled=False)
        torch.testing.assert_close(first, got, atol=0, rtol=0)
        for key, trace in ledger.items():
            self.assertEqual(trace.mix.item(), 0)
            self.assertTrue(torch.isfinite(trace.state).all())
            torch.testing.assert_close(trace.state, trace.prior_state, atol=0, rtol=0)
            t = key[1]
            if t == 0:
                torch.testing.assert_close(got[key[0], t], head.value(self.x[key[0], t]))
        ordinal = torch.arange(4, dtype=F64)
        q = rope(head.query(self.x[0, :4]), ordinal)
        k = rope(head.key(self.x[0, :4]), ordinal)
        v = head.value(self.x[0, :4])
        dense = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(got[0, :4], dense, atol=1e-12, rtol=1e-12)
        self.assertTrue(read_metrics(ledger)[0])

    def test_state_is_finite_with_active_multi_slot_recursion(self):
        head = self.head(0.25, rounds=12)
        got, ledger = head(self.x, self.docs, trace=True)
        metrics, overlap = read_metrics(ledger)
        self.assertTrue(torch.isfinite(got).all())
        self.assertTrue(all(math.isfinite(r["state_norm"]) and r["state_norm"] < 100 for r in metrics))
        self.assertEqual(len(overlap), 2 * 7 * 12)
        self.assertTrue(any(r["pair_contribution"] > 0 for r in metrics))
        grad = torch.autograd.grad(got.square().mean(), head.init.weight)[0]
        self.assertTrue(torch.isfinite(grad).all() and grad.norm().item() > 0)

    def test_auxiliary_labels_and_rejected_candidates(self):
        proposals = torch.tensor([0.4, -0.3, 0.5, 0.1], dtype=F64, requires_grad=True)
        labels = frozenset({(0, 1), (0, 2)})
        pool = ((1, 0), (2, 0), (1, 2), (2, 1))
        obs = RelationObservation(pool, proposals, labels)
        lm = proposals.square().sum()
        disabled, _ = training_loss(lm, 0.0, iter(()))
        self.assertIs(disabled, lm)
        extra, cover = relation_loss([obs], lm)
        self.assertEqual(cover.represented, 2)
        grad = torch.autograd.grad(extra, proposals)[0]
        self.assertTrue((grad[:2] < 0).all() and (grad[2:] > 0).all())
        missed, coverage = relation_loss([RelationObservation(pool, proposals, frozenset({(0, 3)}))], lm)
        self.assertEqual(coverage.missed, 1)
        self.assertEqual(missed.item(), 0)


class SyntheticTrainingTests(unittest.TestCase):
    def test_mode_a_and_c_information_boundaries(self):
        torch.manual_seed(12)
        model = PrototypeLM().double()
        tokens = torch.tensor([[1, 2, 3, 1, 2, 3]])
        docs = torch.zeros_like(tokens)
        logits, _ = model(tokens, docs)
        a, _ = model_loss(model, tokens, docs, labels={(0, 0): {(7, 8)}})
        torch.testing.assert_close(a, lm_loss(logits, tokens, docs), atol=0, rtol=0)
        c, cover = model_loss(model, tokens, docs, 0.3, {(0, 2): frozenset({(0, 1)})})
        grad_a = torch.autograd.grad(a, model.heads[0].left.weight)[0]
        grad_c = torch.autograd.grad(c, model.heads[0].left.weight)[0]
        self.assertGreater(cover.covered, 0)
        self.assertGreater((grad_c - grad_a).norm().item(), 0)
        with self.assertRaisesRegex(ValueError, "causal document"):
            model_loss(model, tokens, docs, 1.0, {(0, 1): frozenset({(0, 4)})})
        self.assertEqual(len(interventions(model, tokens, docs)["round_marginal"]), 1)

    def test_cross_process_checkpoint_restores_rng_cursor_parameters(self):
        torch.manual_seed(74)
        model = PrototypeLM().double()
        optimizer = torch.optim.AdamW(model.parameters())
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=os.environ.get("CRA_TEST_CHECKPOINTS")) as directory:
            path = Path(directory) / "cross-process.pt"
            save(path, model, optimizer, 4, stream_id="cross-process")
            expected_rng = torch.rand(3).tolist()
            code = """
import json, sys, torch
from pathlib import Path
from cra_next.checkpoint import restore
from cra_next.lm import PrototypeLM
m = PrototypeLM().double()
o = torch.optim.AdamW(m.parameters())
cursor = restore(Path(sys.argv[1]), m, o, stream_id='cross-process')
print(json.dumps([cursor, torch.rand(3).tolist(), m.embedding.weight[0].tolist()]))
"""
            output = subprocess.check_output([sys.executable, "-B", "-c", code, str(path)], cwd=root,
                                             text=True, timeout=30, stderr=subprocess.PIPE)
            self.assertEqual(json.loads(output), [4, expected_rng, model.embedding.weight[0].tolist()])

    def test_cpu_update_resume_and_learning(self):
        for seed in (71, 72):
            torch.manual_seed(seed)
            model = PrototypeLM(heads=1).double()
            opt = torch.optim.AdamW(model.parameters(), lr=0.045)
            batches = (torch.tensor([[1, 2, 3, 1, 2, 3]]), torch.tensor([[2, 3, 1, 2, 3, 1]]))
            def update(m, optimizer, cursor):
                tokens = batches[cursor % len(batches)]
                docs = torch.zeros_like(tokens)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = model_loss(m, tokens, docs)
                loss.backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
                optimizer.step()
                return loss.item()
            before = model.embedding.weight.detach().clone()
            curve = [update(model, opt, step) for step in range(7)]
            self.assertLess(curve[-1], 0.75 * curve[0])
            self.assertFalse(torch.equal(before, model.embedding.weight))
            with tempfile.TemporaryDirectory(dir=os.environ.get("CRA_TEST_CHECKPOINTS")) as directory:
                path = Path(directory) / "synthetic.pt"
                save(path, model, opt, len(curve), stream_id="synthetic-cycle")
                with self.assertRaises(FileExistsError):
                    save(path, model, opt, 0, stream_id="synthetic-cycle")
                want_rng = torch.rand(4)
                expect = update(model, opt, len(curve))
                other = PrototypeLM(heads=1).double()
                opt_other = torch.optim.AdamW(other.parameters(), lr=0.045)
                with self.assertRaisesRegex(ValueError, "binding mismatch"):
                    restore(path, other, opt_other, stream_id="other-data")
                mismatch = PrototypeLM(heads=1, strength=0.0).double()
                with self.assertRaisesRegex(ValueError, "binding mismatch"):
                    restore(path, mismatch, torch.optim.AdamW(mismatch.parameters()), stream_id="synthetic-cycle")
                cursor = restore(path, other, opt_other, stream_id="synthetic-cycle")
                torch.testing.assert_close(torch.rand(4), want_rng, atol=0, rtol=0)
                self.assertEqual(update(other, opt_other, cursor), expect)
                for a, b in zip(model.parameters(), other.parameters(), strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
            print(f"synthetic fixture seed={seed}: first={curve[0]:.6f} last={curve[-1]:.6f}, resume=exact")


if __name__ == "__main__":
    unittest.main()
