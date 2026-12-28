"""Compare full same-weight FlashCRA ledgers and every model gradient."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from cra_training.config import Profile, config_for
from cra_training.flashcra import make_model
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.selection import segment_layout

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from parity_utils import TOLERANCE, build_model, case_tensors, flatten_valid, load_case


def fixture(arm, variant):
    case, oracle, _ = load_case(arm)
    eager, _ = build_model(case, "fp32")
    model = make_model(eager.config, arm, variant).cuda()
    model.load_state_dict(eager.state_dict())
    tokens, segments, lengths = case_tensors(case)
    tokens, segments = tokens.cuda(), segments.cuda()
    logits, pairs = model(tokens, segments, record_pairs=True)
    loss = causal_loss(logits, causal_targets(tokens, segments))
    loss.backward()
    expected = oracle["fp32"]
    want_logits = torch.tensor([row for sample in expected["logits"] for row in sample])
    logit_error = float((flatten_valid(logits.detach().cpu(), lengths) - want_logits).abs().max())
    grad_error = max(float((p.grad.cpu() - torch.tensor(expected["gradients"][n]).reshape(p.shape)).abs().max())
                     for n, p in model.named_parameters())
    loss_error = abs(float(loss.detach()) - expected["mean_loss"])
    pair_exact = arm != "C0" or all([list(map(list, read)) for read in a] == b
                                   for a, b in zip(pairs, expected["pairs"], strict=True))
    passed = pair_exact and max(logit_error, grad_error) < TOLERANCE["fp32"] and loss_error < 1e-5
    return dict(passed=passed, pair_exact=pair_exact, logits_max_abs=logit_error,
                gradient_max_abs=grad_error, loss_abs=loss_error)


def capture(arm, cfg, tokens, segments, variant, seed, precision, tie_endpoints):
    model = ThreeArmDecoder(cfg, arm) if variant == "eager" else make_model(cfg, arm, variant)
    model.initialize(seed=seed)
    if tie_endpoints:
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.endswith((".pair_left", ".pair_right")):
                    parameter.zero_()
    model.cuda()
    backend = Backend("fp32" if precision == "bf16_native" else precision)
    context = (torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16_native"
               else contextlib.nullcontext())
    with context:
        logits, _ = model(tokens, segments, backend=backend, record_trajectory=arm == "C0", chunk=256)
        loss = causal_loss(logits, causal_targets(tokens, segments))
    loss.backward()
    ledger = [[round_.cpu() for round_ in block] for block in (model.trajectory or [])]
    grads = {n: p.grad.cpu() for n, p in model.named_parameters()}
    return logits.detach().cpu(), float(loss.detach()), ledger, grads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--tie-endpoints", action="store_true", help="zero only endpoint projections")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = config_for(args.arm, Profile.PARAM_MATCHED)
    gen = torch.Generator().manual_seed(args.seed + 1)
    tokens = torch.randint(cfg.vocab, (args.batch, args.context), generator=gen).cuda()
    segments = torch.zeros_like(tokens)
    if args.packed:
        segments[:] = torch.arange(args.context, device="cuda") // 137
        segments[:, -7:] = -1
        if args.batch > 1:
            segments[-1] = -1
    mask = segment_layout(segments.cpu()).valid
    oracle = fixture(args.arm, args.variant) if args.precision == "fp32" else {"status": "NOT_RUN"}
    base = capture(args.arm, cfg, tokens, segments, "eager", args.seed, args.precision, args.tie_endpoints)
    torch.cuda.empty_cache()
    ours = capture(args.arm, cfg, tokens, segments, args.variant, args.seed, args.precision, args.tie_endpoints)
    pairs = []
    for block, (left, right) in enumerate(zip(base[2], ours[2], strict=True), 1):
        for round_, (a, b) in enumerate(zip(left, right, strict=True)):
            a, b = a[mask], b[mask]
            eq = (a == b).all(-1).all(-1)
            pairs.append(dict(block=block, round=round_, ordered_reads=eq.numel(), equal=int(eq.sum())))
    candidates = {name: float((ours[3][name] - gradient).abs().max()) for name, gradient in base[3].items()}
    maximum = max(candidates.values())
    grad_error = (sum(float((ours[3][n] - g).square().sum()) for n, g in base[3].items()) /
                  sum(float(g.square().sum()) for g in base[3].values())) ** 0.5
    logit_error = float((ours[0] - base[0]).abs().max())
    loss_error = abs(ours[1] - base[1])
    pairs_exact = all(p["equal"] == p["ordered_reads"] for p in pairs)
    passed = oracle.get("passed", args.precision != "fp32") and pairs_exact and max(maximum, logit_error) < TOLERANCE["fp32"] and loss_error < 1e-5
    result = dict(variant=args.variant, arm=args.arm, batch=args.batch, context=args.context, seed=args.seed,
                  packed=args.packed, tie_endpoints=args.tie_endpoints, precision=args.precision,
                  status="PASS" if passed else "FAIL", width8_oracle=oracle,
                  ordered_pairs=pairs, pairs_exact=pairs_exact, logits_max_abs=logit_error, loss_abs=loss_error,
                  gradient_relative_l2=grad_error, gradient_max_abs=maximum, gradients_max_abs_by_name=candidates)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.variant, result["status"], "pairs", sum(p["equal"] for p in pairs), "/",
          sum(p["ordered_reads"] for p in pairs), "logit", logit_error,
          "max grad", maximum, "oracle", oracle, flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
