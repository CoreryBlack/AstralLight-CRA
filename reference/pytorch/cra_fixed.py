"""Independent eager PyTorch reference for the CRA v0.5.1 fixed attention increment.

Read a single JSON case on stdin and write its CPU output, trace and VJP to
stdout. No optimization, architecture fitting, or verification assertions live
here; the Rust verifier compares this output to the separate Rust forward path.
"""

import json
import math
import sys

import torch


def rotate(vector, ordinal, base):
    if base is None:
        return vector
    pairs = vector.reshape(-1, 2)
    steps = torch.arange(pairs.shape[0], dtype=vector.dtype)
    phase = ordinal * (base ** (-2 * steps / vector.numel()))
    c, s = phase.cos(), phase.sin()
    x, y = pairs.unbind(dim=1)
    return torch.stack((c * x - s * y, s * x + c * y), dim=1).flatten()


def select_pairs(positions, left, right, relation_query, shortlist, cap, selection=None):
    # Hard retrieval is deliberately detached. It is not a differentiable
    # relaxation; the selected feature rows remain in the autograd graph.
    query = relation_query.detach()
    left_scores = (left.detach() @ query).tolist()
    right_scores = (right.detach() @ query).tolist()
    left_order = sorted(range(len(positions)), key=lambda i: (-left_scores[i], i))
    right_order = sorted(range(len(positions)), key=lambda j: (-right_scores[j], j))
    lhs, rhs = left_order[:shortlist], right_order[:shortlist]
    candidates = sorted(
        (l + r, l, i, j)
        for l, i in enumerate(lhs)
        for r, j in enumerate(rhs)
        if i != j
    )
    if selection is not None:
        def role(scores, order):
            margin = None if shortlist >= len(order) else scores[order[shortlist - 1]] - scores[order[shortlist]]
            return {"scores": scores, "ranking": [positions[i] for i in order], "cutoff_margin": margin}
        boundary = [list(item[:2]) for item in candidates[cap - 1:cap + 1]] if len(candidates) > cap else None
        selection.append({"positions": positions, "left": role(left_scores, left_order),
                          "right": role(right_scores, right_order), "pair_cap_boundary_keys": boundary})
    return [(i, j) for _, _, i, j in candidates[:cap]]


def full_projection(weight, value):
    return weight @ value


def bf16_projection(weight, value):
    # Quantized forward values with identity VJP at the cast; matmul is FP32.
    def rounded(x):
        return x.detach().to(torch.bfloat16).to(torch.float32) + (x - x.detach())
    return rounded(weight) @ rounded(value)


def project(rows, segments, head, rope_base, linear=full_projection):
    keys, values = {}, {}
    counts = {}
    for index, segment in enumerate(segments):
        if segment is None:
            continue
        ordinal = counts.get(segment, 0)
        counts[segment] = ordinal + 1
        keys[index] = rotate(linear(head["key"], rows[index]), ordinal, rope_base)
        values[index] = linear(head["value"], rows[index])
    left, right = {}, {}
    if "left" in head:
        left = {i: linear(head["left"], k) for i, k in keys.items()}
        right = {i: linear(head["right"], k) for i, k in keys.items()}
    return keys, values, left, right


def forward_head(x, positions, cache, w, spec, history, linear=full_projection, forced=None):
    keys, values, left, right = cache
    key = torch.stack([keys[i] for i in positions])
    value = torch.stack([values[i] for i in positions])
    if spec["pair_enabled"]:
        a = torch.stack([left[i] for i in positions])
        b = torch.stack([right[i] for i in positions])
    states = torch.tanh(linear(w["init"], x)[None, :] + w["slot_ids"])
    base_query = linear(w["query"], x)
    for _ in range(spec["rounds"]):
        updated, reads = [], []
        for state in states.unbind():
            query = rotate(base_query + linear(w["state_query"], state), len(positions) - 1, spec["rope_base"])
            p = torch.softmax((key @ query) / math.sqrt(query.numel()), dim=0)
            single = p @ value
            features = torch.cat((x, state))
            pairs, pair_weights = [], []
            gate = x.new_zeros(())
            read = single
            scheduled = None if forced is None else next(forced)
            if spec["pair_enabled"]:
                relation_query = linear(w["pair_query"], features)
                if scheduled is None:
                    pairs = select_pairs(positions, a, b, relation_query, spec["shortlist"], spec["pair_cap"], history.get("selection"))
                else:
                    ids = tuple(map(tuple, scheduled))
                    if len(ids) > spec["pair_cap"] or len(set(ids)) != len(ids) or any(i == j for i, j in ids):
                        raise ValueError("invalid replay pairs")
                    pairs = [(positions.index(i), positions.index(j)) for i, j in ids]
                if pairs:
                    i, j = zip(*pairs)
                    i, j = list(i), list(j)
                    relation = a[i] * b[j]
                    logits = relation @ relation_query / math.sqrt(relation_query.numel())
                    mix = torch.softmax(logits, dim=0)
                    r = linear(w["pair_value"], torch.cat((value[i], value[j], relation), dim=1).T).T
                    gate = torch.sigmoid(linear(w["pair_gate"], features) + w["pair_bias"])[0]
                    read = (1 - gate) * single + gate * (mix @ r)
                    pair_weights = mix.detach().tolist()
            elif scheduled:
                raise ValueError("replay pairs with disabled relation branch")
            elif "selection" in history:
                history["selection"].append(None)
            state = state + torch.sigmoid(linear(w["write_gate"], torch.cat((features, read))) + w["write_bias"]) * linear(w["delta"], read)
            history["pairs"].append([(positions[i], positions[j]) for i, j in pairs])
            history["continuous"].extend(p.detach().tolist() + pair_weights + [float(gate.detach())] + read.detach().tolist() + state.detach().tolist())
            updated.append(state)
            reads.append(read)
        states = torch.stack(updated)
    pool_query = linear(w["pool_input"], x)
    projected_states = linear(w["pool_state"], states.T).T
    pool = torch.softmax(projected_states @ pool_query, dim=0)
    y = pool @ torch.stack(reads)
    history["continuous"].extend(pool.detach().tolist() + y.detach().tolist())
    return y


def evaluate(case, dtype, linear=full_projection, forced_pairs=None, observe_selection=False):
    forced = None if forced_pairs is None else iter(forced_pairs)
    leaves = {
        name: torch.tensor(value["values"], dtype=dtype).reshape(value["shape"]).requires_grad_()
        for name, value in case["leaves"].items()
    }
    spec = case["spec"]
    heads = [
        {name.split(".", 1)[1]: value for name, value in leaves.items() if name.startswith(f"h{head}.")}
        for head in range(spec["heads"])
    ]
    history = {"pairs": [], "continuous": []}
    if observe_selection and forced is None:
        history["selection"] = []
    output = []
    for sample, segments in enumerate(case["segments"]):
        rows = leaves[f"input.{sample}"]
        cache = [project(rows, segments, head, spec["rope_base"], linear) for head in heads]
        for t, segment in enumerate(segments):
            if segment is None:
                output.append(torch.zeros_like(rows[t]))
                continue
            positions = [i for i, previous in enumerate(segments[:t + 1]) if previous == segment]
            per_head = [forward_head(rows[t], positions, c, w, spec, history, linear, forced) for w, c in zip(heads, cache)]
            output.append(linear(leaves["output"], torch.cat(per_head)))
    if forced is not None and next(forced, None) is not None:
        raise ValueError("trailing replay pairs")
    out = torch.stack(output).flatten()
    loss = out @ torch.tensor(case["cotangent"], dtype=dtype)
    grads = torch.autograd.grad(loss, tuple(leaves.values()), allow_unused=True)
    return {
        "increment": out.detach().tolist(), "loss": float(loss.detach()), **history,
        "gradients": {
            name: (grad if grad is not None else torch.zeros_like(leaves[name])).flatten().tolist()
            for name, grad in zip(leaves, grads)
        },
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    case = json.load(sys.stdin)
    if sys.argv[1:] == ["--bf16-policy"]:
        result = evaluate(case["case"], torch.float32, bf16_projection, case["forced_pairs"], observe_selection=True)
        if case["forced_pairs"] is None:
            baseline = evaluate(case["case"], torch.float32, observe_selection=True)
            result["fp32_selection"] = baseline["selection"]
            result["fp32_pairs"] = baseline["pairs"]
        result.update(torch_version=str(torch.__version__), device="cpu")
        json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))
        return
    if sys.argv[1:]:
        raise ValueError("expected no arguments or --bf16-policy")
    json.dump({
        "torch_version": str(torch.__version__), "device": "cpu", "python_version": sys.version.split()[0],
        "fp64": evaluate(case, torch.float64), "fp32": evaluate(case, torch.float32),
    }, sys.stdout, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
