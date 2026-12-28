"""Optional listwise relation supervision; no label is a forward input."""

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

import torch
from torch import Tensor

Pair = tuple[int, int]


@dataclass(frozen=True, slots=True)
class RelationObservation:
    pool: tuple[Pair, ...]
    scores: Tensor
    positives: frozenset[Pair]


@dataclass(frozen=True, slots=True)
class Coverage:
    unlabeled: int
    missed: int
    covered: int
    positives: int
    represented: int


def relation_loss(observations: Iterable[RelationObservation], like: Tensor) -> tuple[Tensor, Coverage]:
    terms = []
    unlabeled = missed = covered = positives = represented = 0
    for example in observations:
        pool, scores, labels = example.pool, example.scores, example.positives
        if scores.shape != (len(pool),) or len(set(pool)) != len(pool):
            raise ValueError("relation loss requires a unique scored pool")
        if not labels:
            unlabeled += 1
            continue
        canonical = [(min(a, b), max(a, b)) for a, b in pool]
        idx = [i for i, pair in enumerate(canonical) if pair in labels]
        positives += len(labels)
        represented += len(labels.intersection(canonical))
        if not idx:
            missed += 1
            continue
        covered += 1
        terms.append(torch.logsumexp(scores, 0) - torch.logsumexp(scores[idx], 0))
    coverage = Coverage(unlabeled, missed, covered, positives, represented)
    return (torch.stack(terms).mean() if terms else like.new_zeros(())), coverage


def training_loss(
    lm: Tensor,
    relation_weight: float = 0.0,
    observations: Iterable[RelationObservation] = (),
) -> tuple[Tensor, Coverage | None]:
    if not isfinite(relation_weight) or relation_weight < 0:
        raise ValueError("relation weight must be finite and nonnegative")
    if relation_weight == 0:
        return lm, None
    auxiliary, coverage = relation_loss(observations, lm)
    return lm + relation_weight * auxiliary, coverage
