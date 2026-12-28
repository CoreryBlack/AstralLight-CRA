"""Isolated research diagnostics for model-produced ledgers and intervention logits."""

from collections import defaultdict
from itertools import combinations

import torch

from .lm import lm_loss


def _jaccard(left, right):
    union = set(left) | set(right)
    return len(set(left) & set(right)) / len(union) if union else None


def read_metrics(traces):
    rows = []
    by_query_round = defaultdict(list)
    for (batch, pos, turn, slot), t in traces.items():
        by_query_round[batch, pos, turn].append((batch, pos, turn, slot))
        other_round = traces.get((batch, pos, turn - 1, slot))
        record = {
            "batch": batch, "query": pos, "round": turn + 1, "slot": slot,
            "mix": t.mix.item(),
            "position_norm": t.position.norm().item(), "pair_norm": t.pair.norm().item(),
            "position_contribution": ((1 - t.mix) * t.position).norm().item(),
            "pair_contribution": (t.mix * t.pair).norm().item(),
            "branch_cosine": torch.nn.functional.cosine_similarity(t.position, t.pair, dim=0).item(),
            "state_norm": t.state.norm().item(),
            "update_relative": ((t.state - t.prior_state).norm() / t.prior_state.norm().clamp_min(1e-12)).item(),
            "prior_round_jaccard": _jaccard(t.selected, other_round.selected) if other_round else None,
            "shortlist_pairs": len(t.pool), "selected_pairs": len(t.selected),
        }
        rows.append(record)
    overlap = []
    for keys in by_query_round.values():
        for left, right in combinations(keys, 2):
            a, b = traces[left], traces[right]
            overlap.append((left, right, _jaccard(a.selected, b.selected),
                            1 - torch.nn.functional.cosine_similarity(a.state, b.state, dim=0).item()))
    return rows, overlap


@torch.no_grad()
def interventions(model, tokens, documents):
    """Hold prototype weights fixed; these are diagnostics, not retrained ablations."""
    def measure(**kw):
        logits, _ = model(tokens, documents, **kw)
        return lm_loss(logits, tokens, documents).item()

    curves = [measure(rounds=r) for r in range(1, model.heads[0].rounds + 1)]
    return {"round_loss": curves,
            "round_marginal": [a - b for a, b in zip(curves, curves[1:])],
            "pair_off_minus_full": measure(pair_enabled=False) - curves[-1]}
