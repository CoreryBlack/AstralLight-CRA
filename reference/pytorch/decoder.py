"""Standalone eager CPU PyTorch decoder reference for CRA-EXP-001.

The protocol is deliberately JSON-only: one input case is read from stdin and one
FP64/FP32 result (or a mixed-precision result with ``--mixed``) is written to
stdout. The model uses the supplied leaves verbatim; it does not download or
install anything.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import torch


_ROPE_BASE = 10_000.0
_EPS = 1.0e-5
_CONFIG_FIELDS = {
    "width",
    "heads",
    "ffn",
    "blocks",
    "vocab",
    "context",
    "selected",
    "relation",
    "slot_width",
    "slots",
    "shortlist",
    "pair_cap",
    "rounds",
}


class _DiscardingList:
    """Sink for the unused continuous CRA trace."""

    def extend(self, _values: Any) -> None:
        return None


def _load_sibling(name: str) -> ModuleType:
    """Load a sibling oracle without relying on sys.path under ``python -I``."""

    path = Path(__file__).resolve().with_name(f"{name}.py")
    module_spec = importlib.util.spec_from_file_location(f"{name}_sibling", path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"cannot load reference: {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


_CRA_FIXED = _load_sibling("cra_fixed")
_Projection = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_PairHistory = list[list[tuple[int, int]]]


def _fail(message: str) -> None:
    raise ValueError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_case(raw: Any) -> tuple[str, dict[str, int | list[int]], list[list[dict[str, int] | None]], dict[str, dict[str, Any]]]:
    if not isinstance(raw, dict):
        _fail("input must be an object")
    if set(raw) != {"arm", "config", "batch", "leaves"}:
        _fail("input keys must be arm, config, batch, leaves")

    arm = raw["arm"]
    if arm not in {"T0", "L0", "C0"}:
        _fail("arm must be T0, L0, or C0")

    config = raw["config"]
    if not isinstance(config, dict) or set(config) != _CONFIG_FIELDS:
        _fail("config does not match serde Config")
    for name, value in config.items():
        if name == "selected":
            if (
                not isinstance(value, list)
                or len(value) != 3
                or any(not _is_int(item) for item in value)
            ):
                _fail("selected must contain three integers")
        elif not _is_int(value):
            _fail(f"config field {name} must be an integer")

    width = int(config["width"])
    heads = int(config["heads"])
    ffn = int(config["ffn"])
    blocks = int(config["blocks"])
    vocab = int(config["vocab"])
    context = int(config["context"])
    selected = [int(item) for item in config["selected"]]
    relation = int(config["relation"])
    slot_width = int(config["slot_width"])
    slots = int(config["slots"])
    shortlist = int(config["shortlist"])
    pair_cap = int(config["pair_cap"])
    rounds = int(config["rounds"])
    if (
        width <= 0
        or width > 1024
        or heads <= 0
        or width % heads != 0
        or (width // heads) % 2 != 0
        or not 1 <= ffn <= 4096
        or not 3 <= blocks <= 24
        or not 2 <= vocab <= 32768
        or not 1 <= context <= 1024
        or selected[0] == 0
        or selected[2] > blocks
        or any(left >= right for left, right in zip(selected, selected[1:]))
        or not 1 <= relation <= 128
        or not 1 <= slot_width <= 128
        or not 1 <= slots <= 16
        or not 1 <= shortlist <= 32
        or not 1 <= pair_cap <= 128
        or not 1 <= rounds <= 8
    ):
        _fail("invalid decoder configuration")

    batch = raw["batch"]
    if not isinstance(batch, list):
        _fail("batch must be a list")
    parsed_batch: list[list[dict[str, int] | None]] = []
    for sample in batch:
        if not isinstance(sample, list) or len(sample) > context:
            _fail("each batch sample must fit context")
        parsed_sample: list[dict[str, int] | None] = []
        for row in sample:
            if row is None:
                parsed_sample.append(None)
                continue
            if not isinstance(row, dict) or set(row) != {"token", "segment"}:
                _fail("batch rows must be null or token/segment objects")
            token = row["token"]
            segment = row["segment"]
            if not _is_int(token) or not 0 <= token < vocab:
                _fail("token index is outside vocabulary")
            if not _is_int(segment) or not 0 <= segment <= 0xFFFF_FFFF:
                _fail("segment must be a u32")
            parsed_sample.append({"token": int(token), "segment": int(segment)})
        parsed_batch.append(parsed_sample)

    leaves = raw["leaves"]
    if not isinstance(leaves, dict) or "embedding.weight" not in leaves:
        _fail("leaves must contain embedding.weight")
    for name, leaf in leaves.items():
        if not isinstance(name, str) or not isinstance(leaf, dict):
            _fail("each leaf must be a named object")
        if set(leaf) != {"shape", "values"}:
            _fail(f"leaf {name} must contain shape and values")
        shape = leaf["shape"]
        values = leaf["values"]
        if (
            not isinstance(shape, list)
            or any(not _is_int(axis) or axis < 0 for axis in shape)
            or not isinstance(values, list)
            or any(isinstance(value, (list, dict)) for value in values)
        ):
            _fail(f"invalid shape or flat values for leaf {name}")
        expected = math.prod(shape)
        if expected != len(values):
            _fail(f"leaf {name} value count does not match shape")
        if any(not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in values):
            _fail(f"leaf {name} contains a non-finite or non-numeric value")

    normalized_config: dict[str, int | list[int]] = {
        "width": width,
        "heads": heads,
        "ffn": ffn,
        "blocks": blocks,
        "vocab": vocab,
        "context": context,
        "selected": selected,
        "relation": relation,
        "slot_width": slot_width,
        "slots": slots,
        "shortlist": shortlist,
        "pair_cap": pair_cap,
        "rounds": rounds,
    }
    return arm, normalized_config, parsed_batch, leaves


def _targets(batch: list[list[dict[str, int] | None]]) -> list[list[int | None]]:
    result: list[list[int | None]] = []
    for sample in batch:
        next_by_segment: dict[int, int] = {}
        labels: list[int | None] = [None] * len(sample)
        for index in range(len(sample) - 1, -1, -1):
            row = sample[index]
            if row is None:
                continue
            segment = row["segment"]
            labels[index] = next_by_segment.get(segment)
            next_by_segment[segment] = row["token"]
        result.append(labels)
    if not any(label is not None for sample in result for label in sample):
        _fail("batch without next-token targets")
    return result


def _make_leaves(raw_leaves: dict[str, dict[str, Any]], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    leaves: dict[str, torch.Tensor] = {}
    for name, raw_leaf in raw_leaves.items():
        shape = tuple(int(axis) for axis in raw_leaf["shape"])
        tensor = torch.tensor(raw_leaf["values"], dtype=dtype, device="cpu")
        leaves[name] = tensor.reshape(shape).detach().requires_grad_(True)
    return leaves


def _leaf(leaves: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    try:
        return leaves[name]
    except KeyError as error:
        raise ValueError(f"missing model leaf: {name}") from error


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    scale = torch.sqrt(torch.mean(x * x) + _EPS)
    return x * weight / scale


def _dense_rotate(vector: torch.Tensor, ordinal: int) -> torch.Tensor:
    """Independent dense MHA RoPE matching the Rust pair ordering."""

    pairs = vector.reshape(-1, 2)
    steps = torch.arange(pairs.shape[0], dtype=vector.dtype, device=vector.device)
    phase = ordinal * (_ROPE_BASE ** (-2.0 * steps / vector.numel()))
    cosine = torch.cos(phase)
    sine = torch.sin(phase)
    x, y = pairs.unbind(dim=1)
    return torch.stack((cosine * x - sine * y, sine * x + cosine * y), dim=1).flatten()


def _dense_attention(
    rows: list[torch.Tensor],
    segments: list[int | None],
    block: dict[str, Any],
    config: dict[str, int | list[int]],
    linear: _Projection = _CRA_FIXED.full_projection,
) -> list[torch.Tensor]:
    width = int(config["width"])
    head_width = width // int(config["heads"])
    per_head: list[list[torch.Tensor]] = [[] for _ in range(len(block["heads"]))]
    for head_index, head in enumerate(block["heads"]):
        cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        head_rows: list[torch.Tensor] = []
        for row, segment in zip(rows, segments):
            if segment is None:
                head_rows.append(row.new_zeros(head_width))
                continue
            prefix = cache.setdefault(segment, [])
            ordinal = len(prefix)
            key = _dense_rotate(linear(head["key"], row), ordinal)
            query = _dense_rotate(linear(head["query"], row), ordinal)
            value = linear(head["value"], row)
            prefix.append((key, value))
            keys = torch.stack([item[0] for item in prefix])
            values = torch.stack([item[1] for item in prefix])
            scores = (keys @ query) / math.sqrt(head_width)
            weights = torch.softmax(scores, dim=0)
            head_rows.append(torch.sum(weights[:, None] * values, dim=0))
        per_head[head_index] = head_rows

    output: list[torch.Tensor] = []
    for index, segment in enumerate(segments):
        if segment is None:
            output.append(rows[index].new_zeros(width))
            continue
        concatenated = torch.cat([head_rows[index] for head_rows in per_head], dim=0)
        output.append(linear(block["output"], concatenated))
    return output


def _cra_head_weights(
    leaves: dict[str, torch.Tensor], block_number: int, head_number: int, config: dict[str, int | list[int]]
) -> dict[str, torch.Tensor]:
    base = f"block.{block_number}.attention.head.{head_number}"
    slot_count = int(config["slots"])
    return {
        "query": _leaf(leaves, f"{base}.query"),
        "key": _leaf(leaves, f"{base}.key"),
        "value": _leaf(leaves, f"{base}.value"),
        "state_query": _leaf(leaves, f"{base}.state_query"),
        "init": _leaf(leaves, f"{base}.slot_initial"),
        "slot_ids": torch.stack(
            [_leaf(leaves, f"{base}.slot.{slot}.embedding") for slot in range(slot_count)], dim=0
        ),
        "left": _leaf(leaves, f"{base}.pair_left"),
        "right": _leaf(leaves, f"{base}.pair_right"),
        "pair_query": _leaf(leaves, f"{base}.pair_query"),
        "pair_value": _leaf(leaves, f"{base}.pair_value"),
        "pair_gate": _leaf(leaves, f"{base}.pair_gate"),
        "pair_bias": _leaf(leaves, f"{base}.pair_bias"),
        "write_gate": _leaf(leaves, f"{base}.write_gate"),
        "write_bias": _leaf(leaves, f"{base}.write_bias"),
        "delta": _leaf(leaves, f"{base}.write_delta"),
        "pool_input": _leaf(leaves, f"{base}.pool_input"),
        "pool_state": _leaf(leaves, f"{base}.pool_state"),
    }


def _cra_attention(
    rows: list[torch.Tensor],
    segments: list[int | None],
    block: dict[str, Any],
    config: dict[str, int | list[int]],
    history: dict[str, Any],
    linear: _Projection = _CRA_FIXED.full_projection,
    forced: Iterator[list[tuple[int, int]]] | None = None,
) -> list[torch.Tensor]:
    spec = {
        "pair_enabled": True,
        "rounds": int(config["rounds"]),
        "rope_base": _ROPE_BASE,
        "shortlist": int(config["shortlist"]),
        "pair_cap": int(config["pair_cap"]),
    }
    caches = [
        _CRA_FIXED.project(rows, segments, head, _ROPE_BASE, linear=linear)
        for head in block["heads"]
    ]
    output: list[torch.Tensor] = []
    width = int(config["width"])
    for index, segment in enumerate(segments):
        if segment is None:
            output.append(rows[index].new_zeros(width))
            continue
        positions = [
            position
            for position, previous_segment in enumerate(segments[: index + 1])
            if previous_segment == segment
        ]
        pooled_heads = [
            _CRA_FIXED.forward_head(
                rows[index], positions, cache, head, spec, history, linear=linear, forced=forced
            )
            for head, cache in zip(block["heads"], caches)
        ]
        output.append(linear(block["output"], torch.cat(pooled_heads, dim=0)))
    return output


def _make_blocks(
    leaves: dict[str, torch.Tensor], arm: str, config: dict[str, int | list[int]]
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    selected = set(int(item) for item in config["selected"])
    for block_number in range(1, int(config["blocks"]) + 1):
        base = f"block.{block_number}"
        heads: list[dict[str, torch.Tensor]] = []
        is_cra = arm == "C0" and block_number in selected
        for head_number in range(int(config["heads"])):
            head_base = f"{base}.attention.head.{head_number}"
            if is_cra:
                heads.append(_cra_head_weights(leaves, block_number, head_number, config))
            else:
                heads.append(
                    {
                        "query": _leaf(leaves, f"{head_base}.query"),
                        "key": _leaf(leaves, f"{head_base}.key"),
                        "value": _leaf(leaves, f"{head_base}.value"),
                    }
                )
        blocks.append(
            {
                "attention_norm": _leaf(leaves, f"{base}.attention_norm"),
                "ffn_norm": _leaf(leaves, f"{base}.ffn_norm"),
                "gate": _leaf(leaves, f"{base}.ffn.gate"),
                "up": _leaf(leaves, f"{base}.ffn.up"),
                "down": _leaf(leaves, f"{base}.ffn.down"),
                "heads": heads,
                "output": _leaf(leaves, f"{base}.attention.output"),
                "is_cra": is_cra,
            }
        )
    return blocks


def _forward(
    leaves: dict[str, torch.Tensor],
    arm: str,
    config: dict[str, int | list[int]],
    batch: list[list[dict[str, int] | None]],
    *,
    linear: _Projection = _CRA_FIXED.full_projection,
    forced_pairs: list[_PairHistory] | None = None,
) -> tuple[list[list[torch.Tensor]], list[_PairHistory]]:
    if forced_pairs is not None and len(forced_pairs) != len(batch):
        _fail("forced_pairs must contain one ledger per sample")
    embedding = _leaf(leaves, "embedding.weight")
    blocks = _make_blocks(leaves, arm, config)
    selected = set(int(item) for item in config["selected"])
    all_logits: list[list[torch.Tensor]] = []
    all_pairs: list[_PairHistory] = []
    width = int(config["width"])
    for sample_index, sample in enumerate(batch):
        forced = None if forced_pairs is None else iter(forced_pairs[sample_index])
        segments = [None if row is None else row["segment"] for row in sample]
        states = [
            embedding[row["token"]] if row is not None else embedding.new_zeros(width)
            for row in sample
        ]
        # One ledger per sample, consumed in block/row/head/round/slot order.
        sample_pairs: _PairHistory = []
        for block_number, block in enumerate(blocks, start=1):
            executions = 2 if arm == "L0" and block_number in selected else 1
            for _execution in range(executions):
                normalized = [
                    _rms_norm(state, block["attention_norm"]) for state in states
                ]
                if block["is_cra"]:
                    history: dict[str, Any] = {
                        "pairs": sample_pairs,
                        "continuous": _DiscardingList(),
                    }
                    try:
                        attended = _cra_attention(
                            normalized, segments, block, config, history, linear=linear, forced=forced
                        )
                    except StopIteration as error:
                        raise ValueError(f"forced_pairs sample {sample_index} is missing CRA reads") from error
                else:
                    attended = _dense_attention(normalized, segments, block, config, linear=linear)
                updated: list[torch.Tensor] = []
                for state, read, segment in zip(states, attended, segments):
                    if segment is None:
                        updated.append(state)
                        continue
                    state = state + read
                    ffn_input = _rms_norm(state, block["ffn_norm"])
                    gate = linear(block["gate"], ffn_input)
                    up = linear(block["up"], ffn_input)
                    hidden = torch.sigmoid(gate) * gate * up
                    updated.append(state + linear(block["down"], hidden))
                states = updated
        if forced is not None and next(forced, None) is not None:
            _fail(f"forced_pairs sample {sample_index} has trailing CRA reads")
        final_norm = _leaf(leaves, "final_norm")
        sample_logits = [
            linear(embedding, _rms_norm(state, final_norm))
            if segment is not None
            else embedding.new_zeros(int(config["vocab"]))
            for state, segment in zip(states, segments)
        ]
        all_logits.append(sample_logits)
        all_pairs.append(sample_pairs)
    return all_logits, all_pairs


def _loss(
    logits: list[list[torch.Tensor]], targets: list[list[int | None]]
) -> torch.Tensor:
    terms: list[torch.Tensor] = []
    for sample_logits, sample_targets in zip(logits, targets):
        for row_logits, target in zip(sample_logits, sample_targets):
            if target is not None:
                terms.append(torch.logsumexp(row_logits, dim=0) - row_logits[target])
    if not terms:
        _fail("batch without next-token targets")
    return torch.stack(terms, dim=0).mean()


def _finite_tensor(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        _fail(f"non-finite {name}")


def _evaluate_leaves(
    leaves: dict[str, torch.Tensor],
    arm: str,
    config: dict[str, int | list[int]],
    batch: list[list[dict[str, int] | None]],
    targets: list[list[int | None]],
    *,
    linear: _Projection = _CRA_FIXED.full_projection,
    forced_pairs: list[_PairHistory] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    logits, pairs = _forward(leaves, arm, config, batch, linear=linear, forced_pairs=forced_pairs)
    for sample in logits:
        for row in sample:
            _finite_tensor(row, "logits")
    loss = _loss(logits, targets)
    _finite_tensor(loss, "mean loss")
    gradients = torch.autograd.grad(
        loss, tuple(leaves.values()), allow_unused=True
    )
    named_gradients: dict[str, torch.Tensor] = {}
    for name, leaf, gradient in zip(leaves, leaves.values(), gradients):
        if gradient is None:
            gradient = torch.zeros_like(leaf)
        _finite_tensor(gradient, f"gradient for {name}")
        named_gradients[name] = gradient.detach()
    result = {
        "logits": [
            [row.detach().cpu().tolist() for row in sample] for sample in logits
        ],
        "targets": targets,
        "mean_loss": float(loss.detach().cpu().item()),
        "gradients": {
            name: gradient.cpu().reshape(-1).tolist() for name, gradient in named_gradients.items()
        },
        "pairs": pairs,
    }
    return result, named_gradients


def _evaluate(
    raw_leaves: dict[str, dict[str, Any]],
    arm: str,
    config: dict[str, int | list[int]],
    batch: list[list[dict[str, int] | None]],
    targets: list[list[int | None]],
    dtype: torch.dtype,
) -> dict[str, Any]:
    leaves = _make_leaves(raw_leaves, dtype)
    result, _ = _evaluate_leaves(leaves, arm, config, batch, targets)
    return result


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = json.load(sys.stdin)
    result = {
        "torch_version": str(torch.__version__),
        "python_version": sys.version.split()[0],
        "device": "cpu",
    }
    if sys.argv[1:] == ["--mixed"]:
        result.update(_load_sibling("decoder_mixed").evaluate(raw, sys.modules[__name__]))
    else:
        arm, config, batch, raw_leaves = _read_case(raw)
        targets = _targets(batch)
        result.update(
            fp64=_evaluate(raw_leaves, arm, config, batch, targets, torch.float64),
            fp32=_evaluate(raw_leaves, arm, config, batch, targets, torch.float32),
        )
    json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
