"""Small CPU-only decoder for correctness and synthetic learning, not a formal arm."""

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .head import CraHead
from .objective import RelationObservation, training_loss


@dataclass(frozen=True, slots=True)
class Budget:
    slots: int = 2
    rounds: int = 2
    shortlist: int = 4
    pair_cap: int = 6


class PrototypeLM(nn.Module):
    def __init__(self, vocab=12, width=8, heads=2, relation=3, state=4, ffn=12,
                 budget=Budget(), strength=0.25):
        super().__init__()
        if heads < 1 or width < 1 or width % heads:
            raise ValueError("positive width must divide evenly across heads")
        self.configuration = dict(vocab=vocab, width=width, heads=heads, relation=relation,
                                  state=state, ffn=ffn, budget=asdict(budget), strength=strength)
        self.embedding = nn.Embedding(vocab, width)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.heads = nn.ModuleList(CraHead(width, width // heads, relation, state,
                                           budget.slots, budget.rounds, budget.shortlist,
                                           budget.pair_cap, strength) for _ in range(heads))
        self.output = nn.Linear(width, width, bias=False)
        self.after = nn.RMSNorm(width, eps=1e-5)
        self.gate = nn.Linear(width, ffn, bias=False)
        self.up = nn.Linear(width, ffn, bias=False)
        self.down = nn.Linear(ffn, width, bias=False)
        self.final = nn.RMSNorm(width, eps=1e-5)

    def forward(self, tokens, documents, *, trace=False, rounds=None, pair_enabled=True):
        residual = self.embedding(tokens)
        x = self.norm(residual)
        outputs, traces = zip(*(head(x, documents, trace=trace, rounds=rounds, pair_enabled=pair_enabled)
                                for head in self.heads), strict=True)
        h = residual + self.output(torch.cat(outputs, dim=-1))
        y = self.after(h)
        hidden = self.final(h + self.down(F.silu(self.gate(y)) * self.up(y)))
        return F.linear(hidden, self.embedding.weight), traces if trace else ()


def lm_loss(logits: Tensor, tokens: Tensor, documents: Tensor) -> Tensor:
    mask = documents[:, 1:] == documents[:, :-1]
    if not mask.any():
        raise ValueError("batch has no next-token targets inside a document")
    return F.cross_entropy(logits[:, :-1][mask], tokens[:, 1:][mask])


def model_loss(model, tokens, documents, relation_weight=0.0, labels=None):
    # Labels are joined with the sampled proposal ledger after forward, never injected into it.
    logits, ledger = model(tokens, documents, trace=relation_weight != 0)
    lm = lm_loss(logits, tokens, documents)
    if relation_weight == 0:
        return lm, None
    labels = {} if labels is None else labels
    rows, length = documents.shape
    for (batch, query), pairs in labels.items():
        if not 0 <= batch < rows or not 0 <= query < length:
            raise ValueError("invalid relation label query")
        for left, right in pairs:
            if not (0 <= left < right <= query and documents[batch, left] == documents[batch, query]
                    and documents[batch, right] == documents[batch, query]):
                raise ValueError("relation label crosses the causal document boundary")
    observations = (
        RelationObservation(trace.pool, trace.proposal, labels[(batch, query)])
        for head in ledger for (batch, query, _round, _slot), trace in head.items()
        if (batch, query) in labels
    )
    return training_loss(lm, relation_weight, observations)
