"""Independent FP64 scalar block reference using Python's C-double arithmetic."""

import math


def dot(left, right):
    return math.fsum(x * y for x, y in zip(left, right, strict=True))


def softmax(scores):
    if not scores:
        return []
    peak = max(scores)
    masses = [math.exp(x - peak) for x in scores]
    scale = math.fsum(masses)
    return [x / scale for x in masses]


def weighted(weights, rows, width):
    return [math.fsum(w * row[j] for w, row in zip(weights, rows, strict=True)) for j in range(width)]


def blend(previous, candidate, gate):
    return [p + gate * (v - p) for p, v in zip(previous, candidate, strict=True)]


def linear(p, name, x):
    w = p[name + ".weight"]
    b = p.get(name + ".bias", [0.0] * len(w))
    return [dot(row, x) + bias for row, bias in zip(w, b, strict=True)]


def rotary(x, time):
    out = []
    for i in range(0, len(x), 2):
        theta = time / (10000 ** (i / len(x)))
        c, s = math.cos(theta), math.sin(theta)
        out.extend((x[i] * c - x[i + 1] * s, x[i] * s + x[i + 1] * c))
    return out


def sigmoid(x):
    if x < 0:
        e = math.exp(x)
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(-x))


def reference_head(p, tokens, documents, *, rounds, shortlist, cap, strength):
    """Scalar single row, contiguous documents; returns final read and pair ledgers."""
    output, ledgers = [], {}
    start = 0
    for t, x in enumerate(tokens):
        if t == 0 or documents[t] != documents[t - 1]:
            start = t
        keys = [rotary(linear(p, "key", tokens[j]), j - start) for j in range(start, t + 1)]
        values = [linear(p, "value", tokens[j]) for j in range(start, t + 1)]
        left, right = ([linear(p, op, k) for k in keys] for op in ("left", "right"))
        state = [[math.tanh(i + b) for i, b in zip(linear(p, "init", x), ident, strict=True)]
                 for ident in p["slot_id"]]
        for rd in range(rounds):
            reads, next_states = [], []
            for m, s in enumerate(state):
                q = rotary([a + b for a, b in zip(linear(p, "query", x), linear(p, "state_query", s),
                                                  strict=True)], t - start)
                rel = linear(p, "relation_query", x + s)
                single = weighted(softmax([dot(q, k) / math.sqrt(len(q)) for k in keys]), values, len(q))
                ea, eb = [dot(rel, k) for k in left], [dot(rel, k) for k in right]
                a = sorted(range(len(keys)), key=lambda i: (-ea[i], i))[:shortlist]
                b = sorted(range(len(keys)), key=lambda i: (-eb[i], i))[:shortlist]
                pairs = [(a[i], b[j]) for d in range(len(a) + len(b) - 1)
                         for i in range(len(a)) for j in [d - i] if 0 <= j < len(b) and a[i] != b[j]][:cap]
                zs, vs = [], []
                for i, j in pairs:
                    f = [a * b for a, b in zip(left[i], right[j], strict=True)]
                    zs.append((dot(rel, f) + strength * (ea[i] + eb[j])) / math.sqrt(len(rel)))
                    vs.append(linear(p, "pair_value", values[i] + values[j] + f))
                pair = weighted(softmax(zs), vs, len(q))
                gate = sigmoid(linear(p, "mix", x + s)[0]) if pairs else 0.0
                read = blend(single, pair, gate)
                update = linear(p, "delta", read)
                write = [sigmoid(z) for z in linear(p, "write", x + s + read)]
                next_states.append([a + b * c for a, b, c in zip(s, write, update, strict=True)])
                reads.append(read)
                ledgers[t, rd, m] = tuple((start + i, start + j) for i, j in pairs)
            state = next_states
        pooled = softmax([dot(linear(p, "pool_query", x), linear(p, "pool_state", s)) for s in state])
        output.append(weighted(pooled, reads, len(reads[0])))
    return output, ledgers
