"""Stress endpoint tie order at formal shapes; preserve mismatches as evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cra_training.flashcra_triton import select_scores, tiled_endpoint
from cra_training.model import Backend
from cra_training.selection import stable_topk_desc


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--context", type=int, choices=(1024, 2048, 4096), default=1024)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.manual_seed(813)
    backend = Backend("fp32")
    b, t, h, s, d, l = 1, a.context, 8, 3, 32, 8
    q = torch.randn((b, 256, h, s, d), device="cuda")
    center = torch.randn((b, 1, h, d), device="cuda")
    perturbation = torch.randn((b, t, h, d), device="cuda")
    starts = torch.zeros((b, t), device="cuda", dtype=torch.long)
    begin = t - q.shape[1]
    legal = torch.arange(t, device="cuda")[None, :] <= torch.arange(begin, t, device="cuda")[:, None]
    output = []
    for name, endpoints in (("random", perturbation), ("ties", center.expand_as(perturbation)),
                            ("near_ties", center + perturbation * 2 ** -23)):
        scores = backend.selection_einsum("btha,bqhsa->bqhst", endpoints, q)
        expected, want_ok = stable_topk_desc(scores, legal[None, :, None, None], l)
        for key, (got, valid) in (("scores", select_scores(scores, starts, begin, l)),
                                  ("tiled", tiled_endpoint(endpoints, q, starts, begin, l))):
            exact = ((got == expected) & (valid == want_ok)).all(-1)
            matching_sets = (got.sort(-1).values == expected.sort(-1).values).all(-1)
            row = dict(input=name, variant=key, ordered_groups=exact.numel(), exact=int(exact.sum()),
                       equal_sets=int(matching_sets.sum()))
            if not bool(exact.all()):
                where = (~exact).nonzero()[0].tolist()
                source = scores[tuple(where)]
                ref = expected[tuple(where)]
                obs = got[tuple(where)]
                row["first_difference"] = dict(query_head_slot=where, eager_indices=ref.tolist(),
                                               tiled_indices=obs.tolist(), eager_scores_of_eager=source[ref].tolist(),
                                               eager_scores_of_candidate=source[obs].tolist())
            output.append(row)
    a.output.write_text(json.dumps(dict(seed=813, context=t, cases=output), indent=2, allow_nan=False) + "\n")
    for row in output:
        print(row["variant"], row["input"], f'{row["exact"]}/{row["ordered_groups"]}', flush=True)


if __name__ == "__main__":
    main()
