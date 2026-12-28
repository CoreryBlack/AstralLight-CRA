"""CPU research implementation of the first-generation single-head CRA equations."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
from torch import Tensor, nn

from .selector import hard_indices, selected_logits, weighted_read


@dataclass(slots=True)
class ReadTrace:
    pool: tuple[tuple[int, int], ...]
    proposal: Tensor
    selected: tuple[tuple[int, int], ...]
    position: Tensor
    pair: Tensor
    mix: Tensor
    prior_state: Tensor
    state: Tensor
    read: Tensor


def rope(value: Tensor, ordinal: Tensor) -> Tensor:
    rates = 10000.0 ** (-torch.arange(0, value.shape[-1], 2, dtype=value.dtype, device=value.device)
                        / value.shape[-1])
    angle = ordinal[..., None] * rates
    first, second = value[..., 0::2], value[..., 1::2]
    return torch.stack((first * angle.cos() - second * angle.sin(),
                        first * angle.sin() + second * angle.cos()), dim=-1).flatten(-2)


class CraHead(nn.Module):
    def __init__(self, width: int, head: int, relation: int, state: int, slots: int, rounds: int,
                 shortlist: int, pair_cap: int, strength: float = 0.0):
        super().__init__()
        if min(width, head, relation, state, slots, rounds) < 1 or head % 2:
            raise ValueError("positive dimensions and even head width required")
        if min(shortlist, pair_cap) < 0 or not isfinite(strength) or strength < 0:
            raise ValueError("invalid pair budget or selector strength")
        self.head, self.relation, self.slots, self.rounds = head, relation, slots, rounds
        self.shortlist, self.pair_cap, self.strength = shortlist, pair_cap, strength
        self.slot_id = nn.Parameter(torch.zeros(slots, state))
        self.query = nn.Linear(width, head, bias=False)
        self.key = nn.Linear(width, head, bias=False)
        self.value = nn.Linear(width, head, bias=False)
        self.init = nn.Linear(width, state, bias=False)
        self.state_query = nn.Linear(state, head, bias=False)
        self.left = nn.Linear(head, relation, bias=False)
        self.right = nn.Linear(head, relation, bias=False)
        self.relation_query = nn.Linear(width + state, relation, bias=False)
        self.pair_value = nn.Linear(2 * head + relation, head, bias=False)
        self.mix = nn.Linear(width + state, 1)
        self.write = nn.Linear(width + state + head, state)
        self.delta = nn.Linear(head, state, bias=False)
        self.pool_query = nn.Linear(width, state, bias=False)
        self.pool_state = nn.Linear(state, state, bias=False)
        nn.init.normal_(self.slot_id, std=0.02)

    def forward(self, x: Tensor, documents: Tensor, *, trace: bool = False,
                rounds: int | None = None, pair_enabled: bool = True):
        rounds = self.rounds if rounds is None else rounds
        if not 1 <= rounds <= self.rounds or x.ndim != 3 or documents.shape != x.shape[:2]:
            raise ValueError("invalid round count or packed batch shape")
        if x.device.type != "cpu" or documents.device.type != "cpu" or documents.dtype != torch.long:
            raise ValueError("the prototype requires CPU tensors and integer document IDs")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("empty tensors are not packed inputs")
        rows, traces = [], {}
        for batch, documents_row in enumerate(documents.tolist()):
            row, completed = [], set()
            for pos, doc in enumerate(documents_row):
                if pos == 0 or doc != documents_row[pos - 1]:
                    if doc in completed:
                        raise ValueError("document IDs must occupy contiguous runs")
                    completed.add(doc)
                    start = pos
                row.append(pos - start)
            ordinal = torch.tensor(row, dtype=x.dtype, device=x.device)
            keys = rope(self.key(x[batch]), ordinal)
            values = self.value(x[batch])
            left, right = self.left(keys), self.right(keys)
            outputs = []
            for pos, offset in enumerate(row):
                start = pos - offset
                token = x[batch, pos]
                state = torch.tanh(self.init(token)[None, :] + self.slot_id)
                query = self.query(token)
                for turn in range(rounds):
                    updates, reads = [], []
                    for slot, previous in enumerate(state.unbind(0)):
                        pair_input = torch.cat((token, previous))
                        q = rope(query + self.state_query(previous), ordinal[pos])
                        single = ((keys[start:pos + 1] @ q / sqrt(self.head)).softmax(0)
                                  @ values[start:pos + 1])
                        rel_q = self.relation_query(pair_input)
                        pool, proposal, chosen, pair = self._read_pairs(
                            rel_q, left, right, values, start, pos, pair_enabled, trace,
                        )
                        gate = self.mix(pair_input).sigmoid().squeeze(0) if chosen else single.new_zeros(())
                        read = (1.0 - gate) * single + gate * pair
                        new = previous + self.write(torch.cat((pair_input, read))).sigmoid() * self.delta(read)
                        updates.append(new)
                        reads.append(read)
                        if trace:
                            traces[batch, pos, turn, slot] = ReadTrace(
                                pool, proposal, chosen, single, pair, gate, previous, new, read,
                            )
                    state = torch.stack(updates)
                weights = (self.pool_state(state) @ self.pool_query(token)).softmax(0)
                outputs.append(weights @ torch.stack(reads))
            rows.append(torch.stack(outputs))
        return torch.stack(rows), traces

    def _read_pairs(self, rel_q, left, right, values, start, pos, enabled, trace):
        if not enabled or not self.shortlist or not (self.pair_cap or trace):
            return (), rel_q.new_empty(0), (), values.new_zeros(self.head)
        # Hard ordering follows the frozen rank traversal. Score rescaling is only for read logits.
        ea = left[start:pos + 1] @ rel_q
        eb = right[start:pos + 1] @ rel_q
        a = [start + index for index in hard_indices(ea, self.shortlist).tolist()]
        b = [start + index for index in hard_indices(eb, self.shortlist).tolist()]
        order = sorted((i + j, i, j) for i in range(len(a)) for j in range(len(b)))
        pool = tuple((a[i], b[j]) for _, i, j in order if a[i] != b[j])
        chosen = pool[:self.pair_cap]
        n_score = len(pool) if trace else len(chosen)
        if n_score == 0:
            return (), rel_q.new_empty(0), (), values.new_zeros(self.head)
        i, j = torch.tensor(pool[:n_score], dtype=torch.long, device=rel_q.device).unbind(-1)
        if trace or self.strength:
            proposal = (ea[i - start] + eb[j - start]) / sqrt(self.relation)
        else:
            proposal = rel_q.new_empty(0)
        if not chosen:
            return pool, proposal, (), values.new_zeros(self.head)
        i, j = i[:len(chosen)], j[:len(chosen)]
        features = left[i] * right[j]
        read = features @ rel_q / sqrt(self.relation)
        indices = torch.arange(len(chosen), device=rel_q.device)
        logits = selected_logits(read, proposal, indices, self.strength)
        pair, _ = weighted_read(logits, self.pair_value(torch.cat((values[i], values[j], features), dim=-1)))
        return pool, proposal, chosen, pair
