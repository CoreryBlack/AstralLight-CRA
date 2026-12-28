"""A100 numerical verification of the CRA-R β path before training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from cra_training.data import PackedStream, Packing, batch_tensors
from cra_training.model import Backend, causal_targets_packed

from . import data_gate
from .train import attach_beta, build_model, initial_hash, source_sha256, verify


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha", required=True)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    protocol, data = verify(root, args.protocol.resolve(strict=True), args.protocol_sha,
                            args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    stream = PackedStream(data.documents(data_gate.TRAIN_SPLIT),
                          Packing(data.context, 8, data.vocab), 20261202)
    rows = stream.next_batch()
    tokens, segments = batch_tensors(rows)
    labels = causal_targets_packed(tokens, segments)
    mask = labels >= 0
    tokens, segments, labels = tokens.cuda(), segments.cuda(), labels.cuda()
    mask = mask.cuda()

    model = build_model({"seed": protocol["seed"], "rescore_beta": 0.0})
    frozen_hash = initial_hash(model)
    model = model.cuda()
    beta_model = build_model({"seed": protocol["seed"], "rescore_beta": 0.0})
    beta_model.load_state_dict({key: value.cpu() for key, value in model.state_dict().items()})
    attach_beta(beta_model, protocol["rescore_beta"])
    beta_model = beta_model.cuda()

    def forward_loss(candidate, record):
        candidate.train()
        candidate.zero_grad(set_to_none=True)
        logits, _ = candidate(tokens, segments, backend=Backend("fp32"),
                              record_trajectory=record)
        loss = torch.nn.functional.cross_entropy(logits[mask], labels[mask], reduction="mean")
        loss.backward()
        return logits.detach(), float(loss.detach())

    zero_logits, zero_loss = forward_loss(model, True)
    zero_trajectory = model.trajectory
    beta_logits, beta_loss = forward_loss(beta_model, True)
    beta_trajectory = beta_model.trajectory
    report = {
        "format": "cra-r-hv-gpu-verify-v1",
        "status": "PASS",
        "source_sha256": source_sha256(),
        "initial_weights_sha256": frozen_hash,
        "protocol_initial_weights_sha256": protocol["initial_weights_sha256"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "zero_loss": zero_loss,
        "beta_loss": beta_loss,
        "logit_max_abs_diff": float((zero_logits - beta_logits).abs().max()),
        "first_block_round0_pairs_equal": bool(torch.equal(zero_trajectory[0][0], beta_trajectory[0][0])),
        "later_blocks_round0_pairs_equal": bool(torch.equal(zero_trajectory[2][0], beta_trajectory[2][0])),
        "all_gradients_finite": all(bool(torch.isfinite(p.grad).all()) for p in beta_model.parameters() if p.grad is not None),
        "gradients_present": sum(1 for p in beta_model.parameters() if p.grad is not None),
        "tensors": sum(1 for _ in beta_model.parameters()),
    }
    zero_grad = getattr(model.block, "4").attention.head["0"].pair_query.grad.clone()
    beta_grad = getattr(beta_model.block, "4").attention.head["0"].pair_query.grad.clone()
    report["pair_query_grad_max_abs_diff"] = float((zero_grad - beta_grad).abs().max())
    report["pair_query_grad_relative_l2"] = float((zero_grad - beta_grad).norm() / zero_grad.norm())
    if not report["first_block_round0_pairs_equal"]:
        report["status"] = "FAIL"
    if not report["all_gradients_finite"] or report["gradients_present"] != report["tensors"]:
        report["status"] = "FAIL"
    if report["logit_max_abs_diff"] == 0.0:
        report["status"] = "FAIL"
    if report["initial_weights_sha256"] != protocol["initial_weights_sha256"]:
        report["status"] = "FAIL"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
