"""Measure full P3 trajectory + replay, isolating capacity tests by process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from bench_flashcra import build, fingerprint
from cra_training.model import Backend, ThreeArmDecoder, causal_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("eager", "p3-remat"), required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.arm, a.context, a.seed, a.packed = "C0", 1024, 77, False
    cfg, model, opt, tokens, segments, labels, hashes = build(a)
    backend = Backend("p3_bf16")

    def reference():
        with torch.no_grad():
            ThreeArmDecoder.forward(model, tokens, segments, backend=Backend("fp32"), record_trajectory=True)
            trajectory = model.trajectory
            model.trajectory = None
            if a.variant == "p3-remat":
                assert a.context <= 32768
                trajectory = [[rows.to(torch.int16) for rows in block] for block in trajectory]
        return trajectory

    ledger = reference()
    with torch.no_grad():
        model(tokens, segments, backend=backend, replay_trajectory=ledger, record_trajectory=True)
        matches = total = 0
        for src, dst in zip(ledger, model.trajectory, strict=True):
            for lhs, rhs in zip(src, dst, strict=True):
                equal = (lhs == rhs).all(-1).all(-1)
                matches += int(equal.sum())
                total += equal.numel()
        model.trajectory = None
    nbytes = sum(t.numel() * t.element_size() for block in ledger for t in block)
    del ledger
    samples = []
    outcome = dict(variant=a.variant, batch=a.batch, context=a.context, policy="p3_bf16", hashes=hashes,
                   ordered_reads=total, exact_reads=matches, trajectory_bytes=nbytes, samples=samples)
    try:
        for step in range(5):
            if step == 2:
                torch.cuda.reset_peak_memory_stats()
            for param in model.parameters():
                param.grad = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            trajectory = reference()
            torch.cuda.synchronize()
            captured = time.perf_counter()
            try:
                logits, _ = model(tokens, segments, backend=backend, replay_trajectory=trajectory)
                loss = causal_loss(logits, labels)
                loss.backward()
                opt.step(1e-4)
                torch.cuda.synchronize()
            finally:
                del trajectory
            finish = time.perf_counter()
            if step >= 2:
                samples.append(dict(trajectory_ms=(captured - start) * 1000,
                                    replay_ms=(finish - captured) * 1000, total_ms=(finish - start) * 1000,
                                    loss=float(loss.detach()), grad_norm=float(opt.last_grad_norm)))
            del logits, loss
        med = statistics.median(s["total_ms"] for s in samples)
        outcome.update(status="PASS" if matches == total else "FAIL", tokens_per_second=tokens.numel() * 1000 / med,
                       weights_after=fingerprint(sorted(model.named_parameters())),
                       gradient_after=fingerprint((n, p.grad) for n, p in sorted(model.named_parameters())))
    except torch.OutOfMemoryError as exc:
        outcome.update(status="OOM", detail=str(exc))
    outcome.update(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    a.output.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")
    print(a.variant, a.batch, outcome["status"], outcome.get("tokens_per_second"),
          outcome["peak_allocated"] / 1e9, matches, total)
    if outcome["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
