"""Deterministic math evaluation and gated training manifests.

The pretraining endpoint is exact-answer accuracy judged by an independent
deterministic verifier.  There is no LLM judge here; GPT-style rubric scores are
out of scope for pretraining evidence.  Greedy decoding is intentionally simple
(full re-forward per token) and is not a performance claim.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from .model import Backend, ThreeArmDecoder


class EvaluationError(RuntimeError):
    pass


_NORMALIZE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """Case/space-insensitive comparison form; no algebraic rewriting."""

    collapsed = _NORMALIZE.sub("", text.strip().lower())
    return collapsed.replace("−", "-").replace("\\left", "").replace("\\right", "")


@dataclass(frozen=True)
class MathProblem:
    problem_id: str
    prompt: str
    answer: str
    family: str = ""
    split: str = "train"


class AnswerVerifier:
    """Deterministic verifier interface; implementations must be independent."""

    name: str = "exact-normalized"

    def verify(self, prediction: str, answer: str) -> bool:
        raise NotImplementedError


class ExactMatchVerifier(AnswerVerifier):
    def verify(self, prediction: str, answer: str) -> bool:
        return normalize_answer(prediction) == normalize_answer(answer)


@dataclass
class EvaluationReport:
    verifier: str
    total: int
    correct: int
    by_family: dict[str, dict[str, int]] = field(default_factory=dict)
    answers_sha256: str = ""

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "verifier": self.verifier,
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "by_family": self.by_family,
            "answers_sha256": self.answers_sha256,
        }


def evaluate_answers(
    problems: Iterable[MathProblem],
    predictions: Iterable[str],
    verifier: AnswerVerifier | None = None,
) -> EvaluationReport:
    verifier = verifier or ExactMatchVerifier()
    problems = list(problems)
    predictions = list(predictions)
    if len(problems) != len(predictions):
        raise EvaluationError("prediction count does not match problem count")
    digest = hashlib.sha256()
    for problem in problems:
        digest.update(problem.problem_id.encode())
        digest.update(b"\0")
        digest.update(problem.answer.encode())
        digest.update(b"\0")
    correct = 0
    by_family: dict[str, dict[str, int]] = {}
    for problem, prediction in zip(problems, predictions):
        ok = verifier.verify(prediction, problem.answer)
        correct += int(ok)
        family = problem.family or "unfiled"
        bucket = by_family.setdefault(family, {"total": 0, "correct": 0})
        bucket["total"] += 1
        bucket["correct"] += int(ok)
    return EvaluationReport(
        verifier=verifier.name,
        total=len(problems),
        correct=correct,
        by_family=by_family,
        answers_sha256=digest.hexdigest(),
    )


@dataclass(frozen=True)
class DecodeConfig:
    max_new_tokens: int = 16
    stop_token: int | None = None
    greedy: bool = True


@torch.no_grad()
def greedy_decode(
    model: ThreeArmDecoder,
    prompt: torch.Tensor,
    segments: torch.Tensor,
    config: DecodeConfig,
    *,
    backend: Backend | None = None,
) -> torch.Tensor:
    """Greedy continuation on one packed sample; recomputes the full prefix.

    ``prompt`` is ``[1, T]`` tokens and ``segments`` is ``[1, T]`` with one
    segment id.  Returned tensor includes the prompt followed by generated
    tokens.  This helper is for correctness/evaluation wiring, not throughput.
    """

    if not config.greedy:
        raise EvaluationError("only greedy decoding is supported")
    if prompt.shape[0] != 1:
        raise EvaluationError("greedy_decode handles one sample")
    tokens = prompt.clone()
    segment = torch.full_like(tokens, int(segments.max()) if int(segments.max()) >= 0 else 0)
    for _ in range(config.max_new_tokens):
        if tokens.shape[1] > model.config.context:
            raise EvaluationError("decode exceeds context")
        logits, _ = model(tokens, segment, backend=backend)
        next_token = int(torch.argmax(logits[0, -1]))
        tokens = torch.cat([tokens, torch.tensor([[next_token]], dtype=tokens.dtype)], dim=1)
        segment = torch.cat([segment, torch.tensor([[int(segment[0, -1])]], dtype=segment.dtype)], dim=1)
        if config.stop_token is not None and next_token == config.stop_token:
            break
    return tokens
