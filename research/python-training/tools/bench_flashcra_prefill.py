"""Synthetic CUDA prefill only; not incremental decode or service throughput."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from cra_training.config import Profile, config_for
from cra_training.flashcra import make_model
from cra_training.model import ThreeArmDecoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="eager")
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = config_for(args.arm, Profile.PARAM_MATCHED)
    model = (ThreeArmDecoder(cfg, args.arm) if args.variant == "eager"
             else make_model(cfg, args.arm, args.variant))
    model.initialize(seed=77)
    model.eval().cuda()
    generator = torch.Generator().manual_seed(78)
    tokens = torch.randint(cfg.vocab, (args.batch, args.context), generator=generator).cuda()
    segments = torch.zeros_like(tokens)
    elapsed = []
    with torch.inference_mode():
        for n in range(7):
            if n == 2:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            logits, _ = model(tokens, segments, chunk=256)
            torch.cuda.synchronize()
            if n >= 2:
                elapsed.append(time.perf_counter() - start)
            del logits
    result = dict(status="PASS", arm=args.arm, variant=args.variant, batch=args.batch,
                  context=args.context, warmup=2, seconds=elapsed,
                  median_prefill_ms=statistics.median(elapsed)*1000,
                  tokens_per_second=tokens.numel()/statistics.median(elapsed),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),
                  mode="cached inputs to full causal logits; no generation or KV cache")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.arm, args.variant, result["median_prefill_ms"], flush=True)


if __name__ == "__main__":
    main()
