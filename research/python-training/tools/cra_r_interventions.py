#!/usr/bin/env python3
"""Frozen-checkpoint interventions for CRA-R: gate, rounds, writeback."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from cra_r_hv import data_gate
from cra_r_hv.train import build_model
from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing, batch_tensors
from cra_training.model import Backend, causal_targets_packed


def loss_of(model, tokens, segments, labels, mask):
    with torch.no_grad(), Backend("fp32").math_mode():
        logits, _ = model(tokens, segments, backend=Backend("fp32"))
        return float(torch.nn.functional.cross_entropy(logits[mask], labels[mask]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    protocol = json.loads(args.protocol.read_text())
    data = data_gate.verify(root, args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = payload["training_state"]["model"]
    config = config_for("C0", Profile.PARAM_MATCHED)
    stream = PackedStream(data.documents("dev-iid"), Packing(1024, 8, 8192), protocol["stream_seed"])
    rows = stream.next_batch()
    tokens, segments = batch_tensors(rows)
    labels = causal_targets_packed(tokens, segments)
    mask = labels >= 0
    tokens, segments, labels, mask = tokens.cuda(), segments.cuda(), labels.cuda(), mask.cuda()

    def model_with(config_override=None):
        target = config if config_override is None else config_override
        model = make(target)
        model.load_state_dict(state, strict=True)
        model.cuda().eval()
        return model

    def make(target):
        from cra_training.flashcra import make_model
        return make_model(target, "C0", "combined", rescore_beta=protocol["rescore_beta"])

    report = {"format": "cra-r-hv-interventions-v1", "step": payload["progress"]["step"],
              "beta": protocol["rescore_beta"], "tokens": int(mask.sum()), "conditions": {}}
    report["conditions"]["normal"] = loss_of(model_with(), tokens, segments, labels, mask)
    report["conditions"]["rounds1"] = loss_of(
        model_with(replace(config, rounds=1)), tokens, segments, labels, mask)
    for name, value in (("pair_bias_off", -1.0e9), ("pair_bias_on", 1.0e9)):
        model = model_with()
        with torch.no_grad():
            for module in model.modules():
                if hasattr(module, "pair_bias"):
                    module.pair_bias.fill_(value)
        report["conditions"][name] = loss_of(model, tokens, segments, labels, mask)
    model = model_with()
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "write_bias"):
                module.write_bias.fill_(-1.0e9)
    report["conditions"]["writeback_off"] = loss_of(model, tokens, segments, labels, mask)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
