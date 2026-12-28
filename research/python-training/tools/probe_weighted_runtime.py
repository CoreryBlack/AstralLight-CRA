#!/usr/bin/env python3
"""Verify the real B8x4 optimizer boundary using synthetic packed inputs."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from unittest.mock import patch

import torch
import torch.nn.functional as F

from cra_training.config import ARMS
from cra_training.data import PackedStream, Packing, batch_tensors
from cra_training.formal_batch import EffectiveBatchTrainer, TokenCounts
from cra_training.formal_model import initial_models
from cra_training.model import Backend
from cra_training.optimizer import AdamW, CosineSchedule, ScheduleConfig

TENSOR_ATOL = 2e-5
LOSS_ATOL = 1e-5


def new_stream():
    rng = torch.Generator().manual_seed(414)
    docs = [torch.randint(1, 8192, (18 + index * 61 % 471,), generator=rng).tolist() for index in range(192)]
    return PackedStream(docs, Packing(1024, 8, 8192), 824)


def collect(stream):
    batches = []
    for _ in range(4):
        rows = stream.next_batch()
        assert rows and len(rows) == 8
        tokens, segments = batch_tensors(rows)
        # A scalar label walk independent of causal_targets_packed().
        labels = torch.full_like(tokens, -1)
        for row_index, row in enumerate(rows):
            for i, ((_, left), (token, right)) in enumerate(zip(row, row[1:])):
                if left == right and token is not None:
                    labels[row_index, i] = token
        batches.append((tokens, segments, labels, int((labels >= 0).sum())))
    return batches


def snapshot(optimizer):
    return {
        'parameters': [p.detach().cpu().clone() for p in optimizer.parameters.values()],
        'first': [p.detach().cpu().clone() for p in optimizer.first.values()],
        'second': [p.detach().cpu().clone() for p in optimizer.second.values()],
    }


def max_abs(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise AssertionError('unexpected tensor layout')
    return max(float((a-b).abs().max()) for a, b in zip(actual, expected))


def capture(model, activations):
    original = F.embedding

    def embedding(indices, weight, *args, **kwargs):
        result = original(indices, weight, *args, **kwargs)
        if weight is model.embedding.weight:
            result.register_hook(lambda grad: activations.append(grad.detach().cpu()))
        return result

    return patch.object(F, 'embedding', embedding)


def verify(arm: str):
    model = initial_models(20261202)[arm].cuda()
    optimizer = AdamW(model.named_parameters(), validate=False)
    initial = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    config = ScheduleConfig(warmup_steps=1, total_steps=20)
    actual = EffectiveBatchTrainer(model, optimizer, CosineSchedule(config), new_stream(), 4)
    actual_activations = []
    actual_grads = []
    original_step = optimizer.step

    def record_step(lr):
        actual_grads.extend(p.grad.detach().cpu().clone() for p in optimizer.parameters.values())
        original_step(lr)

    torch.cuda.reset_peak_memory_stats()
    with capture(model, actual_activations), patch.object(optimizer, 'step', record_step):
        update = actual.step()
    peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    observed = snapshot(optimizer)
    assert optimizer.step_count == actual.scheduler.step == 1
    cursor = actual.stream.checkpoint()
    del actual, optimizer
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial)
    del initial
    torch.cuda.empty_cache()

    reference_stream = new_stream()
    batches = collect(reference_stream)
    micro = [count for _, _, _, count in batches]
    assert len(set(micro)) > 1
    weighted = []
    expected_activations = []
    backend = Backend('fp32')
    with capture(model, expected_activations), backend.math_mode():
        for tokens, segments, labels, count in batches:
            logits, _ = model(tokens.cuda(), segments.cuda(), backend=backend)
            flat = labels.cuda().flatten()
            loss = F.cross_entropy(logits.flatten(end_dim=1), flat, ignore_index=-1, reduction='sum')
            (loss / sum(micro)).backward()
            weighted.append(float(loss.detach()))
            del logits, loss
    expected_grads = [p.grad.detach().cpu().clone() for p in model.parameters()]
    reference_optimizer = AdamW(model.named_parameters(), foreach=False, validate=False)
    reference_schedule = CosineSchedule(config)
    reference_lr = reference_schedule.learning_rate()
    reference_optimizer.step(reference_lr)
    reference_schedule.advance()
    expected = snapshot(reference_optimizer)
    assert reference_optimizer.step_count == reference_schedule.step == 1
    assert cursor == reference_stream.checkpoint()
    assert update.tokens == TokenCounts(
        sum(tokens.numel() for tokens, *_ in batches),
        sum(int((segments >= 0).sum()) for _, segments, *_ in batches),
        sum(micro),
        sum(len(reference_stream.documents[i]) for i in reference_stream.order[:cursor.document]) + cursor.offset + int(cursor.offset > 0),
    )
    assert update.lr == reference_lr
    diffs = {k: max_abs(observed[k], expected[k]) for k in observed}
    diffs['input_activation_gradient'] = max_abs(actual_activations, expected_activations)
    diffs['parameter_gradient'] = max_abs(actual_grads, expected_grads)
    diffs['grad_norm'] = abs(update.grad_norm - reference_optimizer.last_grad_norm)
    diffs['clip'] = abs(update.clip - reference_optimizer.last_clip)
    loss_diff = abs(update.loss - math.fsum(weighted) / sum(micro))
    passed = max(diffs.values()) <= TENSOR_ATOL and loss_diff <= LOSS_ATOL
    return dict(status='PASS' if passed else 'FAIL', arm=arm, per_micro_supervised=micro,
                tokens=asdict(update.tokens), loss_abs_difference=loss_diff, max_abs=diffs,
                peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                tolerances=dict(tensor=TENSOR_ATOL, loss=LOSS_ATOL), shape=[8, 1024, 4], inputs='synthetic')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    result = verify(args.arm)
    print(json.dumps(result, allow_nan=False), flush=True)
    if result['status'] != 'PASS':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
