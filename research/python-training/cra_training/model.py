"""Vectorized three-arm decoder for the Python research backend.

Semantics follow the frozen CRA v0.5.1 operator implemented in
``crates/cra-reference`` and independently in ``reference/pytorch``.  This
module is an independent implementation used for training research: it is not
imported by the oracle, never calls Rust, and is written with batched tensor
operations over batch, position, head, candidate slot, pair and feature axes.

Discrete relation selection stays outside autograd exactly as in the reference
(no straight-through estimator, Gumbel noise, or auxiliary loss).  Shared
prefix K/V are projected once per block and read by broadcast; no full
``[T, T, pairs]`` object is materialized.

Parameter names are the frozen fixture names (``block.4.attention.head.0.query``
and so on) so archived oracle leaves load without renaming.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    ARM_CRA,
    ARMS,
    ConfigError,
    ModelConfig,
    executions,
    is_cra_block,
)
from .precision import POLICIES, PrecisionPolicy, get_policy
from .selection import SegmentLayout, segment_layout, stable_topk_desc

ROPE_BASE = 10_000.0
NORM_EPSILON = 1.0e-5


# ---------------------------------------------------------------------------
# precision policy
# ---------------------------------------------------------------------------


class Backend:
    """Linear-algebra policy for one forward pass.

    ``fp64``/``fp32`` are exact PyTorch dtypes.  ``bf16_simulated`` matches the
    oracle's ``--bf16-policy``: values and weights are rounded to BF16 and the
    matmul runs in FP32, with an identity VJP at the cast.  It is a numerical
    stand-in, not native BF16 hardware execution.

    ``bf16_tc`` casts every hot matmul operand to BF16 and lets cuBLAS use
    Tensor Cores with FP32 accumulation; the result is cast back to FP32 and all
    master weights/moments/normalization/softmax stay FP32.  ``tf32`` keeps FP32
    storage but enables TF32 Tensor Core matmuls.  Both are explicit precision
    policies; they are not the strict FP32/Oracle path and their discrete
    selection drift must be measured separately.
    """

    VALID = tuple(POLICIES)
    flash: frozenset[str] = frozenset()

    def __init__(self, policy: str | PrecisionPolicy = "fp32"):
        spec = get_policy(policy) if isinstance(policy, str) else policy
        spec.validate()
        self.spec = spec
        self.policy = spec.name
        self.tc_dtype: torch.dtype | None = None
        if spec.gemm_mode == "bf16_tc":
            self.tc_dtype = torch.bfloat16
        elif spec.gemm_mode == "fp16_tc":
            self.tc_dtype = torch.float16
        self.selection_strict = spec.endpoint_score_dtype == "fp32"

    @contextlib.contextmanager
    def math_mode(self):
        """Apply this policy's TF32 mode for exactly one call.

        The process-wide ``allow_tf32`` flag is never left mutated, so an FP32
        call cannot inherit Tensor Core math from a previous policy and a
        ``tf32`` call cannot leak TF32 into a later strict call.
        """

        if not torch.cuda.is_available():
            yield
            return
        previous = torch.backends.cuda.matmul.allow_tf32
        desired = self.spec.gemm_mode == "tf32"
        if previous == desired:
            yield
            return
        torch.backends.cuda.matmul.allow_tf32 = desired
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    @property
    def tensor_core(self) -> bool:
        return self.tc_dtype is not None or self.spec.gemm_mode == "tf32"

    @property
    def dtype(self) -> torch.dtype:
        return torch.float64 if self.policy == "fp64" else torch.float32

    def round(self, value: torch.Tensor) -> torch.Tensor:
        if self.policy != "bf16_simulated":
            return value
        detached = value.detach()
        return detached.to(torch.bfloat16).to(torch.float32) + (value - detached)

    def linear(self, weight: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """``value @ weight.T`` for an ``[out, in]`` weight."""

        with self.math_mode():
            if self.policy == "bf16_simulated":
                return torch.matmul(self.round(value), self.round(weight).transpose(-1, -2))
            if self.tc_dtype is not None:
                return F.linear(value.to(self.tc_dtype), weight.to(self.tc_dtype)).float()
            return F.linear(value, weight)

    def head_linear_shared(self, weight: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """Per-head projection of a head-independent value.

        ``weight`` is ``[H, out, in]``; the result adds ``[H, out]`` to the
        value's leading shape.
        """

        if self.policy == "bf16_simulated":
            weight, value = self.round(weight), self.round(value)
        heads, out_features, in_features = weight.shape
        flat = value.reshape(-1, in_features)
        with self.math_mode():
            if self.tc_dtype is not None:
                projected = F.linear(
                    flat.to(self.tc_dtype),
                    weight.reshape(heads * out_features, in_features).to(self.tc_dtype),
                ).float()
            else:
                projected = F.linear(
                    flat, weight.reshape(heads * out_features, in_features)
                )
        return projected.reshape(*value.shape[:-1], heads, out_features)

    def head_linear_perhead(
        self, weight: torch.Tensor, value: torch.Tensor, head_axis: int = -2
    ) -> torch.Tensor:
        """Per-head projection with the head axis at ``head_axis``."""

        if self.policy == "bf16_simulated":
            weight, value = self.round(weight), self.round(value)
        moved = value.movedim(head_axis, -2)
        heads, out_features, in_features = weight.shape
        leading = moved.shape[:-2]
        flat = moved.reshape(-1, heads, in_features)
        with self.math_mode():
            if self.tc_dtype is not None:
                projected = torch.einsum(
                    "nhi,hoi->nho",
                    flat.to(self.tc_dtype),
                    weight.to(self.tc_dtype),
                ).float()
            else:
                projected = torch.einsum("nhi,hoi->nho", flat, weight)
        projected = projected.reshape(*leading, heads, out_features)
        return projected.movedim(-2, head_axis)

    def matmul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # Attention matmuls are not linear layers in the simulated-BF16 oracle;
        # only bf16_tc casts them.  bf16_simulated keeps raw FP32 attention.
        with self.math_mode():
            if self.tc_dtype is not None:
                return torch.matmul(
                    left.to(self.tc_dtype), right.to(self.tc_dtype)
                ).float()
            return torch.matmul(left, right)

    def einsum(self, equation: str, *operands: torch.Tensor) -> torch.Tensor:
        with self.math_mode():
            if self.tc_dtype is not None:
                return torch.einsum(
                    equation, *(operand.to(self.tc_dtype) for operand in operands)
                ).float()
            return torch.einsum(equation, *operands)

    def selection_einsum(
        self, equation: str, *operands: torch.Tensor
    ) -> torch.Tensor:
        """Score/selection GEMM; strict FP32 when the policy protects it."""

        if not self.selection_strict:
            return self.einsum(equation, *operands)
        with self.math_mode():
            if torch.cuda.is_available() and self.spec.gemm_mode == "tf32":
                previous = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    return torch.einsum(equation, *operands)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = previous
            return torch.einsum(equation, *operands)


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------


def rope(vector: torch.Tensor, ordinal: torch.Tensor, base: float = ROPE_BASE) -> torch.Tensor:
    """Interleaved rotary embedding over the last dimension."""

    width = vector.shape[-1]
    pairs = vector.reshape(*vector.shape[:-1], width // 2, 2)
    steps = torch.arange(width // 2, dtype=vector.dtype, device=vector.device)
    inverse = torch.pow(
        torch.as_tensor(base, dtype=vector.dtype, device=vector.device),
        -2.0 * steps / width,
    )
    phase = ordinal[..., None] * inverse
    cosine = phase.cos()[..., None]
    sine = phase.sin()[..., None]
    first, second = pairs.unbind(dim=-1)
    first = first[..., None]
    second = second[..., None]
    rotated = torch.stack(
        (cosine * first - sine * second, sine * first + cosine * second), dim=-1
    )
    return rotated.reshape(vector.shape)


def rms_norm(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    scale = torch.sqrt(torch.mean(value * value, dim=-1, keepdim=True) + NORM_EPSILON)
    return value / scale * weight


def _stack(module: nn.ModuleDict, name: str) -> torch.Tensor:
    return torch.stack([getattr(head, name) for head in module.values()])


def _parameter(shape: tuple[int, ...]) -> nn.Parameter:
    return nn.Parameter(torch.zeros(*shape) if shape else torch.zeros(()))


class _Embedding(nn.Module):
    def __init__(self, vocab: int, width: int):
        super().__init__()
        self.weight = _parameter((vocab, width))


class _DenseHead(nn.Module):
    def __init__(self, width: int, head_width: int):
        super().__init__()
        self.query = _parameter((head_width, width))
        self.key = _parameter((head_width, width))
        self.value = _parameter((head_width, width))


class _SlotIdentity(nn.Module):
    def __init__(self, slot_width: int):
        super().__init__()
        self.embedding = _parameter((slot_width,))


class _CraHead(nn.Module):
    """One CRA head with oracle-matching tensor names and shapes."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.width
        k = config.head_width
        h = config.slot_width
        a = config.relation
        self.query = _parameter((k, d))
        self.key = _parameter((k, d))
        self.value = _parameter((k, d))
        self.state_query = _parameter((k, h))
        self.slot_initial = _parameter((h, d))
        self.slot = nn.ModuleDict(
            {str(index): _SlotIdentity(h) for index in range(config.slots)}
        )
        self.pair_left = _parameter((a, k))
        self.pair_right = _parameter((a, k))
        self.pair_query = _parameter((a, d + h))
        self.pair_value = _parameter((k, 2 * k + a))
        self.pair_gate = _parameter((1, d + h))
        self.pair_bias = _parameter((1,))
        self.write_gate = _parameter((h, d + h + k))
        self.write_bias = _parameter((h,))
        self.write_delta = _parameter((h, k))
        self.pool_input = _parameter((h, d))
        self.pool_state = _parameter((h, h))

    def slot_ids(self) -> torch.Tensor:
        return torch.stack(
            [self.slot[str(index)].embedding for index in range(len(self.slot))]
        )


class DenseAttention(nn.Module):
    """Causal multi-head attention with per-segment RoPE ordinals."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head = nn.ModuleDict(
            {
                str(index): _DenseHead(config.width, config.head_width)
                for index in range(config.heads)
            }
        )
        self.output = _parameter((config.width, config.width))
        self.num_heads = config.heads
        self.head_width = config.head_width

    def forward(
        self,
        x: torch.Tensor,
        layout: SegmentLayout,
        backend: Backend,
        chunk: int = 256,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        heads = self.num_heads
        head_width = self.head_width
        query_weight = _stack(self.head, "query")
        key_weight = _stack(self.head, "key")
        value_weight = _stack(self.head, "value")
        qkv_weight = torch.cat((query_weight, key_weight, value_weight), dim=1)

        ordinal = layout.ordinal.to(x.dtype)[..., None].expand(-1, -1, heads)
        qkv = backend.head_linear_shared(qkv_weight, x)
        queries = rope(qkv[..., :head_width], ordinal)
        keys = rope(qkv[..., head_width : 2 * head_width], ordinal)
        values = qkv[..., 2 * head_width :]

        queries = queries.permute(0, 2, 1, 3)  # [B, H, T, k]
        keys = keys.permute(0, 2, 3, 1)  # [B, H, k, T]
        values = values.permute(0, 2, 1, 3)  # [B, H, T, k]
        positions = torch.arange(length, device=x.device)
        reads: list[torch.Tensor] = []
        for start in range(0, length, chunk):
            stop = min(start + chunk, length)
            block_queries = queries[:, :, start:stop]
            use_experimental_read = bool(
                backend.flash & {"dense-sdpa", "dense-sdpa-math", "dense-vjp", "dense-remat"}
            )
            if not use_experimental_read:
                scores = backend.matmul(block_queries, keys) / math.sqrt(head_width)
            if layout.prefix_mask is not None:
                mask = layout.prefix_mask[:, start:stop][:, None, :, :]
            else:
                mask = (
                    positions[None, None, None, :]
                    <= positions[start:stop][None, None, :, None]
                )
                mask = mask & (
                    positions[None, None, None, :]
                    >= layout.start[:, start:stop].unsqueeze(1).unsqueeze(-1)
                )
            if use_experimental_read:
                reads.append(backend.dense_read(block_queries, keys, values, mask))
            else:
                scores = scores.masked_fill(~mask, float("-inf"))
                weights = torch.softmax(scores, dim=-1)
                reads.append(backend.matmul(weights, values))
        read = torch.cat(reads, dim=2).permute(0, 2, 1, 3).reshape(
            batch, length, heads * head_width
        )
        return backend.linear(self.output, read)


def _pair_slots(shortlist: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    entries = sorted(
        ((left + right) * shortlist + left, left, right)
        for left in range(shortlist)
        for right in range(shortlist)
    )
    left = torch.tensor([item[1] for item in entries], dtype=torch.int64, device=device)
    right = torch.tensor([item[2] for item in entries], dtype=torch.int64, device=device)
    return left, right


def _forced_pair_read(backend, head_offsets, left_sorted, right_sorted, left_values_flat,
                      right_values_flat, relation_query, pair_value_weight, taken_ok, dtype,
                      rescore_beta=0.0):
    shape = (*left_sorted.shape, left_values_flat.shape[-1])
    relation = relation_query.shape[-1]
    flat_left = head_offsets + left_sorted
    flat_right = head_offsets + right_sorted
    left_index_flat = flat_left.reshape(-1)
    right_index_flat = flat_right.reshape(-1)
    left_packed = left_values_flat[left_index_flat].reshape(
        *shape
    )
    right_packed = right_values_flat[right_index_flat].reshape(
        *shape
    )
    left_feature = left_packed[..., :relation]
    right_feature = right_packed[..., :relation]
    features = left_feature * right_feature
    value_left = left_packed[..., relation:]
    value_right = right_packed[..., relation:]
    pair_logits = backend.einsum(
        "bqhspa,bqhsa->bqhsp", features, relation_query
    ) / math.sqrt(relation)
    if rescore_beta:
        proposal = (
            backend.einsum("bqhspa,bqhsa->bqhsp", left_feature, relation_query)
            + backend.einsum("bqhspa,bqhsa->bqhsp", right_feature, relation_query)
        ) / math.sqrt(relation)
        pair_logits = pair_logits + rescore_beta * proposal
    has_pair = taken_ok.any(dim=-1, keepdim=True)
    pair_logits = pair_logits.masked_fill(~taken_ok, -1.0e30)
    pair_weights = torch.softmax(pair_logits, dim=-1)
    pair_weights = pair_weights * has_pair.to(dtype)
    weighted_left = backend.einsum(
        "bqhsp,bqhspk->bqhsk", pair_weights, value_left
    )
    weighted_right = backend.einsum(
        "bqhsp,bqhspk->bqhsk", pair_weights, value_right
    )
    weighted_feature = backend.einsum(
        "bqhsp,bqhspa->bqhsa", pair_weights, features
    )
    weighted_pair = torch.cat(
        (weighted_left, weighted_right, weighted_feature), dim=-1
    )
    pair_read = backend.einsum(
        "bqhsd,hvd->bqhsv", weighted_pair, pair_value_weight
    )
    return pair_read, has_pair, pair_weights


def _shortlist_pair_read(backend, head_offsets, left_index, right_index, left_values_flat,
                         right_values_flat, relation_query, pair_value_weight, left_count,
                         right_count, rank_grid, rank_left, rank_right, take_for_rank, taken_ok, dtype,
                         rescore_beta=0.0):
    batch, block, heads, slots, shortlist = left_index.shape
    pair_cap = taken_ok.shape[-1]
    pair_slots = rank_left.numel()
    packed_width = left_values_flat.shape[-1]
    relation = relation_query.shape[-1]
    device = relation_query.device
    # Shortlist aggregation: only L left/right endpoints are gathered,
    # never a pair-cap-sized value/feature tensor.  Linearities:
    # sum_p w_p v[i_p] = sum_i (sum_{p:i_p=i} w_p) v_i,
    # sum_p w_p (l_i * r_j) = (sum_i w_i l_i) * (sum_j w_j r_j).
    left_short_index = head_offsets + left_index
    right_short_index = head_offsets + right_index
    left_short_packed = left_values_flat[
        left_short_index.reshape(-1)
    ].reshape(batch, block, heads, slots, shortlist, packed_width)
    right_short_packed = right_values_flat[
        right_short_index.reshape(-1)
    ].reshape(batch, block, heads, slots, shortlist, packed_width)
    left_ok = rank_grid < left_count[..., None]
    right_ok = rank_grid < right_count[..., None]
    left_feature = left_short_packed[..., :relation] * left_ok[..., None]
    right_feature = right_short_packed[..., :relation] * right_ok[..., None]
    left_value = left_short_packed[..., relation:] * left_ok[..., None]
    right_value = right_short_packed[..., relation:] * right_ok[..., None]
    l_take = rank_left[take_for_rank]
    r_take = rank_right[take_for_rank]
    left_scaled = left_feature * relation_query.unsqueeze(-2)
    logits_all = backend.einsum(
        "bqhsia,bqhsja->bqhsij", left_scaled, right_feature
    ) / math.sqrt(relation)
    base = (
        torch.arange(
            batch * block * heads * slots, device=device
        ).reshape(batch, block, heads, slots, 1)
        * shortlist
        * shortlist
    )
    flat_take = (base + l_take * shortlist + r_take).reshape(-1)
    pair_logits = logits_all.reshape(-1)[flat_take].reshape(
        batch, block, heads, slots, pair_cap
    )
    if rescore_beta:
        left_proposal = left_scaled.sum(dim=-1) / math.sqrt(relation)
        right_proposal = (
            right_feature * relation_query.unsqueeze(-2)
        ).sum(dim=-1) / math.sqrt(relation)
        proposal_all = left_proposal.unsqueeze(-1) + right_proposal.unsqueeze(-2)
        pair_logits = pair_logits + rescore_beta * proposal_all.reshape(-1)[flat_take].reshape(
            batch, block, heads, slots, pair_cap
        )
    has_pair = taken_ok.any(dim=-1, keepdim=True)
    pair_logits = pair_logits.masked_fill(~taken_ok, -1.0e30)
    pair_weights = torch.softmax(pair_logits, dim=-1)
    pair_weights = pair_weights * has_pair.to(dtype)
    if "scatter" in backend.flash and pair_cap <= pair_slots:
        flat_rank = l_take * shortlist + r_take
        pair_matrix = pair_weights.new_zeros((*pair_weights.shape[:-1], pair_slots)).scatter(
            -1, flat_rank, pair_weights,
        ).reshape(*pair_weights.shape[:-1], shortlist, shortlist)
    else:
        onehot_left = (l_take[..., None] == rank_grid).to(dtype)
        onehot_right = (r_take[..., None] == rank_grid).to(dtype)
        pair_matrix = backend.einsum(
            "bqhsp,bqhspi,bqhspj->bqhsij",
            pair_weights,
            onehot_left,
            onehot_right,
        )
    weight_left = pair_matrix.sum(dim=-1)
    weight_right = pair_matrix.sum(dim=-2)
    mixed_right = backend.einsum(
        "bqhsij,bqhsja->bqhsia", pair_matrix, right_feature
    )
    weighted_feature = backend.einsum(
        "bqhsia,bqhsia->bqhsa", left_feature, mixed_right
    )
    weighted_left = backend.einsum(
        "bqhsi,bqhsik->bqhsk", weight_left, left_value
    )
    weighted_right = backend.einsum(
        "bqhsi,bqhsik->bqhsk", weight_right, right_value
    )
    weighted_pair = torch.cat(
        (weighted_left, weighted_right, weighted_feature), dim=-1
    )
    pair_read = backend.einsum(
        "bqhsd,hvd->bqhsv", weighted_pair, pair_value_weight
    )
    return pair_read, has_pair, pair_weights


def cra_attention(
    module: "CraAttention",
    x: torch.Tensor,
    layout: SegmentLayout,
    backend: Backend,
    config: ModelConfig,
    *,
    record_pairs: bool = False,
    record_trace: bool = False,
    chunk: int = 64,
    forced_rounds: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor] | None, dict[str, Any] | None]:
    """Batched fixed-CRA attention increment in segment-major layout.

    Head, slot, endpoint, pair and feature axes are vectorized; per-position
    selection is exact and remains outside autograd.  The only Python loop is
    over recursion rounds and bounded query chunks.
    """

    batch, length, width = x.shape
    heads = config.heads
    head_width = config.head_width
    h = config.slot_width
    slots = config.slots
    relation = config.relation
    shortlist = config.shortlist
    pair_cap = config.pair_cap
    dtype = x.dtype
    device = x.device
    rescore_beta = float(getattr(module, "rescore_beta", 0.0))

    heads_module = module.head
    query_weight = _stack(heads_module, "query")
    key_weight = _stack(heads_module, "key")
    value_weight = _stack(heads_module, "value")
    state_query_weight = _stack(heads_module, "state_query")
    init_weight = _stack(heads_module, "slot_initial")
    left_weight = _stack(heads_module, "pair_left")
    right_weight = _stack(heads_module, "pair_right")
    pair_query_weight = _stack(heads_module, "pair_query")
    pair_value_weight = _stack(heads_module, "pair_value")
    pair_gate_weight = _stack(heads_module, "pair_gate")
    pair_bias = torch.stack([head.pair_bias for head in heads_module.values()])
    write_gate_weight = _stack(heads_module, "write_gate")
    write_bias = torch.stack([head.write_bias for head in heads_module.values()])
    write_delta_weight = _stack(heads_module, "write_delta")
    pool_input_weight = _stack(heads_module, "pool_input")
    pool_state_weight = _stack(heads_module, "pool_state")
    slot_ids = torch.stack([head.slot_ids() for head in heads_module.values()])

    ordinal = layout.ordinal.to(dtype)
    qkv_init_weight = torch.cat(
        (query_weight, key_weight, value_weight, init_weight), dim=1
    )
    qkv_init = backend.head_linear_shared(qkv_init_weight, x)
    qkv_k = head_width
    qkv_h = h
    base_query = qkv_init[..., :qkv_k]
    keys = rope(
        qkv_init[..., qkv_k : 2 * qkv_k],
        ordinal[..., None].expand(-1, -1, heads),
    )
    values = qkv_init[..., 2 * qkv_k : 3 * qkv_k]  # [B,T,H,k]
    init = qkv_init[..., 3 * qkv_k :]
    left_right_weight = torch.cat((left_weight, right_weight), dim=1)
    left_right = backend.head_linear_perhead(left_right_weight, keys)
    left = left_right[..., :relation]
    right = left_right[..., relation:]

    selection_strict_backend = None
    left_selection = left
    right_selection = right
    if backend.spec.selection_projections == "fp32":
        selection_strict_backend = Backend("fp32")
        keys_selection = rope(
            selection_strict_backend.head_linear_shared(key_weight, x),
            ordinal[..., None].expand(-1, -1, heads),
        )
        selected_endpoints = selection_strict_backend.head_linear_perhead(
            left_right_weight, keys_selection
        )
        left_selection = selected_endpoints[..., :relation]
        right_selection = selected_endpoints[..., relation:]

    # H3: keep the recurrent state path (state -> query/gate/write, read ->
    # write, state -> pool) in strict FP32 even when other GEMMs use Tensor
    # Cores.  The recurrent state itself is FP32 storage in every policy.
    state_strict = backend.spec.protection == "state"
    state_backend = Backend("fp32") if state_strict else backend

    def state_head_linear(weight: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return state_backend.head_linear_perhead(weight, value, head_axis=2)

    state = torch.tanh(init.unsqueeze(3) + slot_ids[None, None])

    rank_left, rank_right = _pair_slots(shortlist, device)
    pair_slots = rank_left.numel()
    take_count = min(pair_cap, pair_slots)
    rank_grid = torch.arange(shortlist, device=device)

    # Static pieces: split projections avoid materializing [x,state] / [x,state,read].
    pair_query_s_weight = pair_query_weight[:, :, width:]
    pair_gate_s_weight = pair_gate_weight[:, :, width:]
    write_s_weight = write_gate_weight[:, :, width : width + h]
    write_r_weight = write_gate_weight[:, :, width + h :]
    x_proj_weight = torch.cat(
        (
            pair_query_weight[:, :, :width],
            pair_gate_weight[:, :, :width],
            write_gate_weight[:, :, :width],
            pool_input_weight,
        ),
        dim=1,
    )
    x_proj = backend.head_linear_shared(x_proj_weight, x)
    x_query_end = relation
    x_gate_end = relation + 1
    x_write_end = relation + 1 + h
    pair_query_x = x_proj[..., :x_query_end]
    pair_gate_x = x_proj[..., x_query_end:x_gate_end]
    write_x = x_proj[..., x_gate_end:x_write_end]
    pool_query = x_proj[..., x_write_end:]
    state_proj_weight = torch.cat(
        (state_query_weight, pair_query_s_weight, pair_gate_s_weight, write_s_weight),
        dim=1,
    )
    read_proj_weight = torch.cat((write_r_weight, write_delta_weight), dim=1)

    values_perm = values.permute(0, 2, 1, 3)  # [B,H,T,k]
    left_values = torch.cat((left, values), dim=-1)
    right_values = torch.cat((right, values), dim=-1)
    packed_width = relation + head_width
    left_values_flat = left_values.permute(0, 2, 1, 3).reshape(
        batch * heads * length, packed_width
    )
    right_values_flat = right_values.permute(0, 2, 1, 3).reshape(
        batch * heads * length, packed_width
    )
    head_offsets = (
        torch.arange(batch, device=device)[:, None, None, None, None] * heads
        + torch.arange(heads, device=device)[None, None, :, None, None]
    ) * length
    prefix_mask = layout.prefix_mask
    if prefix_mask is None:
        positions = torch.arange(length, device=device)
        prefix_mask = (positions[None, None, :] <= positions[None, :, None]) & (
            positions[None, None, :] >= layout.start[:, :, None]
        )

    ledger: list[torch.Tensor] = []
    round_traces: list[dict[str, torch.Tensor]] = []
    latest_read: torch.Tensor | None = None

    for _round in range(config.rounds):
        forced_round = (
            None if forced_rounds is None else forced_rounds[_round]
        )
        state_proj = state_head_linear(state_proj_weight, state)
        state_query = state_proj[..., :head_width]
        pair_query_s = state_proj[:, :, :, :, head_width : head_width + relation]
        pair_gate_s = state_proj[
            ..., head_width + relation : head_width + relation + 1
        ]
        write_s = state_proj[..., head_width + relation + 1 :]
        queries = rope(
            base_query.unsqueeze(3) + state_query,
            ordinal[..., None, None].expand(-1, -1, heads, slots),
        )
        state_chunks: list[torch.Tensor] = []
        read_chunks: list[torch.Tensor] = []
        trace_position: list[torch.Tensor] = []
        trace_pairs: list[torch.Tensor] = []
        trace_gate: list[torch.Tensor] = []
        trace_read: list[torch.Tensor] = []
        trace_state: list[torch.Tensor] = []
        round_pairs = (
            torch.full(
                (batch, length, heads, slots, pair_cap, 2),
                -1,
                dtype=torch.int64,
                device=device,
            )
            if record_pairs
            else None
        )

        for start in range(0, length, chunk):
            stop = min(start + chunk, length)
            block = stop - start
            query_block = queries[:, start:stop]
            state_block = state[:, start:stop]
            # Positions after `stop` are future for every query in this chunk;
            # a full-length score tensor would only add masked work/memory.
            column_stop = length if record_trace else stop
            keys_block = keys[:, :column_stop]
            values_block = values_perm[:, :, :column_stop]
            left_block = left[:, :column_stop]
            right_block = right[:, :column_stop]
            mask_chunk = prefix_mask[:, start:stop, :column_stop]

            if backend.flash & {"remat", "online", "split-vjp"} and not record_trace:
                single = backend.position_read(query_block, keys_block, values_block, mask_chunk)
            else:
                scores = backend.einsum(
                    "bqhsd,bthd->bqhst", query_block, keys_block
                ) / math.sqrt(head_width)
                scores = scores.masked_fill(
                    ~mask_chunk[:, :, None, None, :], float("-inf")
                )
                position_weights = torch.softmax(scores, dim=-1)
                single = backend.einsum(
                    "bqhst,bhtk->bqhsk", position_weights, values_block
                )

            relation_query = pair_query_x[:, start:stop].unsqueeze(
                3
            ) + pair_query_s[:, start:stop]

            if forced_round is not None:
                forced_chunk = forced_round[:, start:stop]
                rows_left = forced_chunk[..., 0]
                rows_right = forced_chunk[..., 1]
                taken_ok = (rows_left >= 0) & (rows_right >= 0)
                base = torch.arange(batch, device=device)[
                    :, None, None, None, None
                ]
                inverse_flat = layout.inverse.reshape(-1)

                def _to_sorted(rows: torch.Tensor) -> torch.Tensor:
                    flat = (base * length + rows.clamp_min(0)).reshape(-1)
                    return inverse_flat[flat].reshape(
                        batch, block, heads, slots, pair_cap
                    )

                left_sorted = _to_sorted(rows_left)
                right_sorted = _to_sorted(rows_right)
            else:
                with torch.no_grad():
                    if selection_strict_backend is not None:
                        state_features_sel = torch.cat(
                            (
                                x[:, start:stop]
                                .unsqueeze(2)
                                .unsqueeze(3)
                                .expand(batch, block, heads, slots, width),
                                state_block,
                            ),
                            dim=-1,
                        )
                        relation_query_sel = selection_strict_backend.head_linear_perhead(
                            pair_query_weight, state_features_sel, head_axis=2
                        )
                    else:
                        relation_query_sel = relation_query
                    if backend.flash & {"scores", "tiled"} and shortlist in (2, 4, 8, 16, 32):
                        left_index, left_valid, right_index, right_valid = backend.endpoints(
                            left_selection[:, :column_stop], right_selection[:, :column_stop],
                            relation_query_sel, layout.start, start, shortlist,
                        )
                    else:
                        endpoint_left = backend.selection_einsum(
                            "btha,bqhsa->bqhst",
                            left_selection[:, :column_stop],
                            relation_query_sel,
                        )
                        endpoint_right = backend.selection_einsum(
                            "btha,bqhsa->bqhst",
                            right_selection[:, :column_stop],
                            relation_query_sel,
                        )
                        prefix_valid = mask_chunk[:, :, None, None, :]
                        left_index, left_valid = stable_topk_desc(
                            endpoint_left, prefix_valid, shortlist
                        )
                        right_index, right_valid = stable_topk_desc(
                            endpoint_right, prefix_valid, shortlist
                        )
                if "pairs" in backend.flash and shortlist in (2, 4, 8, 16, 32) and pair_cap <= pair_slots:
                    left_count, right_count, take_for_rank, taken_ok, left_sorted, right_sorted = backend.pairs(
                        left_index, right_index, left_valid, right_valid, rank_left, rank_right, pair_cap,
                    )
                else:
                    left_count = left_valid.sum(dim=-1)
                    right_count = right_valid.sum(dim=-1)
                    candidate_left = left_index[..., rank_left]
                    candidate_right = right_index[..., rank_right]
                    candidate_ok = (
                        (rank_left < left_count[..., None])
                        & (rank_right < right_count[..., None])
                        & (candidate_left != candidate_right)
                    )
                    priority = torch.arange(pair_slots, device=device)[
                        None, None, None, None, :
                    ] + (~candidate_ok).to(torch.int64) * pair_slots
                    take = torch.topk(
                        priority, take_count, dim=-1, largest=False, sorted=True
                    ).indices
                    if take_count < pair_cap:
                        take_for_rank = torch.cat(
                            [
                                take,
                                torch.zeros(
                                    take.shape[:-1] + (pair_cap - take_count,),
                                    dtype=take.dtype,
                                    device=take.device,
                                ),
                            ],
                            dim=-1,
                        )
                    else:
                        take_for_rank = take
                    taken_ok = torch.gather(candidate_ok, -1, take)
                    left_pair = torch.gather(candidate_left, -1, take)
                    right_pair = torch.gather(candidate_right, -1, take)
                    if take_count < pair_cap:
                        padding = pair_cap - take_count
                        left_pair = torch.cat(
                            [
                                left_pair,
                                torch.zeros(
                                    left_pair.shape[:-1] + (padding,),
                                    dtype=left_pair.dtype,
                                    device=left_pair.device,
                                ),
                            ],
                            dim=-1,
                        )
                        right_pair = torch.cat(
                            [
                                right_pair,
                                torch.zeros(
                                    right_pair.shape[:-1] + (padding,),
                                    dtype=right_pair.dtype,
                                    device=right_pair.device,
                                ),
                            ],
                            dim=-1,
                        )
                        taken_ok = torch.cat(
                            [
                                taken_ok,
                                torch.zeros(
                                    taken_ok.shape[:-1] + (padding,),
                                    dtype=taken_ok.dtype,
                                    device=taken_ok.device,
                                ),
                            ],
                            dim=-1,
                        )
                    left_pair = left_pair * taken_ok.to(torch.int64)
                    right_pair = right_pair * taken_ok.to(torch.int64)

                    # Absolute segment-sorted positions; prefix mask guarantees legality.
                    left_sorted = left_pair
                    right_sorted = right_pair
            if forced_round is not None:
                pair_args = (backend, head_offsets, left_sorted, right_sorted, left_values_flat,
                             right_values_flat, relation_query, pair_value_weight, taken_ok, dtype,
                             rescore_beta)
                if "p3-remat" in backend.flash and torch.is_grad_enabled():
                    pair_read, has_pair, pair_weights = torch.utils.checkpoint.checkpoint(
                        _forced_pair_read, *pair_args, use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    pair_read, has_pair, pair_weights = _forced_pair_read(*pair_args)
            elif backend.policy == "bf16_simulated":
                flat_left = head_offsets + left_sorted
                flat_right = head_offsets + right_sorted
                left_index_flat = flat_left.reshape(-1)
                right_index_flat = flat_right.reshape(-1)
                left_packed = left_values_flat[left_index_flat].reshape(
                    batch, block, heads, slots, pair_cap, packed_width
                )
                right_packed = right_values_flat[right_index_flat].reshape(
                    batch, block, heads, slots, pair_cap, packed_width
                )
                left_feature = left_packed[..., :relation]
                right_feature = right_packed[..., :relation]
                features = left_feature * right_feature
                value_left = left_packed[..., relation:]
                value_right = right_packed[..., relation:]
                pair_logits = backend.einsum(
                    "bqhspa,bqhsa->bqhsp", features, relation_query
                ) / math.sqrt(relation)
                if rescore_beta:
                    proposal = (
                        backend.einsum("bqhspa,bqhsa->bqhsp", left_feature, relation_query)
                        + backend.einsum("bqhspa,bqhsa->bqhsp", right_feature, relation_query)
                    ) / math.sqrt(relation)
                    pair_logits = pair_logits + rescore_beta * proposal
                has_pair = taken_ok.any(dim=-1, keepdim=True)
                pair_logits = pair_logits.masked_fill(~taken_ok, -1.0e30)
                pair_weights = torch.softmax(pair_logits, dim=-1)
                pair_weights = pair_weights * has_pair.to(dtype)
                # The simulated-BF16 oracle rounds each pair's concatenated
                # input before the linear map, so linearity is not applicable.
                pair_input = torch.cat(
                    (
                        backend.round(value_left),
                        backend.round(value_right),
                        backend.round(features),
                    ),
                    dim=-1,
                )
                relation_values = backend.einsum(
                    "bqhspd,hvd->bqhspv",
                    pair_input,
                    backend.round(pair_value_weight),
                )
                pair_read = torch.sum(
                    pair_weights[..., None] * relation_values, dim=-2
                )
            else:
                pair_args = (backend, head_offsets, left_index, right_index, left_values_flat,
                             right_values_flat, relation_query, pair_value_weight, left_count,
                             right_count, rank_grid, rank_left, rank_right, take_for_rank, taken_ok, dtype,
                             rescore_beta)
                if "relation-remat" in backend.flash and torch.is_grad_enabled():
                    pair_read, has_pair, pair_weights = torch.utils.checkpoint.checkpoint(
                        _shortlist_pair_read, *pair_args, use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    pair_read, has_pair, pair_weights = _shortlist_pair_read(*pair_args)

            gate_logit = (
                pair_gate_x[:, start:stop].unsqueeze(3)
                + pair_gate_s[:, start:stop]
                + pair_bias.reshape(1, 1, heads, 1, 1)
            ).squeeze(-1)
            mix_gate = torch.sigmoid(gate_logit) * has_pair[..., 0].to(dtype)
            read = (1.0 - mix_gate[..., None]) * single + mix_gate[..., None] * pair_read

            read_proj = state_head_linear(read_proj_weight, read)
            write_r = read_proj[..., :h]
            delta = read_proj[..., h:]
            write_gate = torch.sigmoid(
                write_x[:, start:stop].unsqueeze(3)
                + write_s[:, start:stop]
                + write_r
                + write_bias[None, None, :, None, :]
            )
            updated_state = state_block + write_gate * delta
            state_chunks.append(updated_state)
            read_chunks.append(read)
            if record_trace:
                trace_position.append(position_weights)
                trace_pairs.append(pair_weights)
                trace_gate.append(mix_gate)
                trace_read.append(read)
                trace_state.append(updated_state)

            if round_pairs is not None:
                row_source = layout.order[:, :, None, None, None].expand(
                    batch, length, heads, slots, pair_cap
                )
                left_rows = torch.gather(row_source, 1, left_sorted)
                right_rows = torch.gather(row_source, 1, right_sorted)
                round_pairs[:, start:stop, :, :, :, 0] = torch.where(
                    taken_ok, left_rows, torch.full_like(left_rows, -1)
                )
                round_pairs[:, start:stop, :, :, :, 1] = torch.where(
                    taken_ok, right_rows, torch.full_like(right_rows, -1)
                )

        state = torch.cat(state_chunks, dim=1)
        latest_read = torch.cat(read_chunks, dim=1)
        if record_trace:
            round_traces.append(
                {
                    "position_weights": torch.cat(trace_position, dim=1),
                    "pair_weights": torch.cat(trace_pairs, dim=1),
                    "mix_gate": torch.cat(trace_gate, dim=1),
                    "read": torch.cat(trace_read, dim=1),
                    "state_after": torch.cat(trace_state, dim=1),
                }
            )
        if round_pairs is not None:
            ledger.append(round_pairs)

    projected = state_head_linear(pool_state_weight, state)
    pool_logits = torch.sum(pool_query[:, :, :, None, :] * projected, dim=-1)
    pool_weights = torch.softmax(pool_logits, dim=-1)
    assert latest_read is not None
    pooled = torch.sum(pool_weights[..., None] * latest_read, dim=-2)
    pooled = pooled.reshape(batch, length, heads * head_width)
    trace = None
    if record_trace:
        trace = {"rounds": round_traces, "pool_weights": pool_weights}
    return (
        backend.linear(module.output, pooled),
        (ledger if record_pairs else None),
        trace,
    )


class CraAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head = nn.ModuleDict(
            {str(index): _CraHead(config) for index in range(config.heads)}
        )
        self.output = _parameter((config.width, config.width))
        # CRA-R/0.1: proposal-score rescoring weight.  Zero is the frozen C0
        # behaviour and adds no parameters; the value is a run configuration.
        self.rescore_beta = 0.0


# ---------------------------------------------------------------------------
# blocks and model
# ---------------------------------------------------------------------------


class _FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate = _parameter((config.ffn, config.width))
        self.up = _parameter((config.ffn, config.width))
        self.down = _parameter((config.width, config.ffn))


class _Block(nn.Module):
    def __init__(self, config: ModelConfig, cra: bool):
        super().__init__()
        self.attention_norm = _parameter((config.width,))
        self.attention = CraAttention(config) if cra else DenseAttention(config)
        self.ffn_norm = _parameter((config.width,))
        self.ffn = _FeedForward(config)
        self.cra = cra

    def run(
        self,
        states: torch.Tensor,
        layout: SegmentLayout,
        backend: Backend,
        config: ModelConfig,
        *,
        record_pairs: bool,
        chunk: int,
        forced_rounds: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        normalized = rms_norm(states, self.attention_norm)
        if self.cra:
            if backend.spec.protection == "cra_chain":
                # H4: run the whole frozen CRA chain in strict FP32 while dense
                # projections/FFN may still use Tensor Cores.
                cra_backend = Backend("fp32")
            else:
                cra_backend = backend
            read, ledger, _trace = cra_attention(
                self.attention,  # type: ignore[arg-type]
                normalized,
                layout,
                cra_backend,
                config,
                record_pairs=record_pairs,
                chunk=chunk,
                forced_rounds=forced_rounds,
            )
        else:
            read = self.attention(normalized, layout, backend, chunk=max(chunk, 64))
            ledger = None
        states = states + read
        normalized = rms_norm(states, self.ffn_norm)
        gate = backend.linear(self.ffn.gate, normalized)
        up = backend.linear(self.ffn.up, normalized)
        hidden = torch.sigmoid(gate) * gate * up
        states = states + backend.linear(self.ffn.down, hidden)
        return states, ledger


class ThreeArmDecoder(nn.Module):
    """T0/L0/C0 decoder built from one frozen configuration."""

    def __init__(self, config: ModelConfig, arm: str, *, chunk: int = 64,
                 rescore_beta: float = 0.0):
        super().__init__()
        config.validate()
        if arm not in ARMS:
            raise ConfigError(f"unknown arm {arm!r}")
        self.config = config
        self.arm = arm
        self.chunk = chunk
        self.rescore_beta = float(rescore_beta)
        self.embedding = _Embedding(config.vocab, config.width)
        self.block = nn.Module()
        for number in range(1, config.blocks + 1):
            self.block.add_module(
                str(number), _Block(config, is_cra_block(config, arm, number))
            )
        for number in range(1, config.blocks + 1):
            block: _Block = getattr(self.block, str(number))
            if block.cra:
                block.attention.rescore_beta = self.rescore_beta
        self.final_norm = _parameter((config.width,))
        self.trajectory: list[list[torch.Tensor]] | None = None
        self.initialize()

    # -- construction -----------------------------------------------------
    def initialize(self, seed: int = 0) -> None:
        """Name-order deterministic initialization, documented for replay.

        Matrices and vectors use ``U(-sqrt(3/fan_in), +sqrt(3/fan_in))`` from a
        torch generator; norms are ones; CRA biases and slot identities are
        zeros.  These are fresh research weights, not Rust RNG state.
        """

        generator = torch.Generator(device="cpu").manual_seed(seed)
        for name, parameter in sorted(self.named_parameters()):
            if (
                name.endswith("attention_norm")
                or name.endswith("ffn_norm")
                or name == "final_norm"
            ):
                nn.init.ones_(parameter)
            elif name.endswith("pair_bias") or name.endswith("write_bias"):
                nn.init.zeros_(parameter)
            elif ".slot." in name and name.endswith(".embedding"):
                nn.init.zeros_(parameter)
            else:
                fan_in = parameter.shape[-1] if parameter.dim() > 1 else parameter.shape[0]
                bound = math.sqrt(3.0 / fan_in)
                with torch.no_grad():
                    parameter.uniform_(-bound, bound, generator=generator)

    # -- inventory --------------------------------------------------------
    def parameter_inventory(self) -> list[dict[str, Any]]:
        return [
            {"name": name, "shape": list(parameter.shape), "elements": parameter.numel()}
            for name, parameter in sorted(self.named_parameters())
        ]

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def stages(self) -> list[dict[str, Any]]:
        result = []
        for number in range(1, self.config.blocks + 1):
            cra = is_cra_block(self.config, self.arm, number)
            for execution in range(1, executions(self.config, self.arm, number) + 1):
                result.append(
                    {
                        "block": number,
                        "execution": execution,
                        "attention": "cra_fixed" if cra else "causal_mha",
                        "attention_rounds": self.config.rounds if cra else 1,
                        "candidate_slots": self.config.slots if cra else 0,
                    }
                )
        return result

    # -- forward ----------------------------------------------------------
    def forward(
        self,
        tokens: torch.Tensor,
        segments: torch.Tensor,
        *,
        backend: Backend | None = None,
        record_pairs: bool = False,
        chunk: int | None = None,
        activation_checkpointing: bool = False,
        replay_trajectory: list[list[torch.Tensor]] | None = None,
        record_trajectory: bool = False,
    ) -> tuple[torch.Tensor, list[list[list[Any]]] | None]:
        if tokens.shape != segments.shape or tokens.dim() != 2:
            raise ValueError("tokens and segments must share shape [B, T]")
        if tokens.shape[1] > self.config.context:
            raise ValueError("batch exceeds frozen context length")
        if not torch.compiler.is_compiling():
            assert_async = getattr(torch, "_assert_async", None)
            if tokens.is_cuda and assert_async is not None:
                # Device-side assertions: no host synchronization in the hot path.
                assert_async((tokens >= 0).all(), "token index outside vocabulary")
                assert_async(
                    (tokens < self.config.vocab).all(),
                    "token index outside vocabulary",
                )
            elif int(tokens.min()) < 0 or int(tokens.max()) >= self.config.vocab:
                raise ValueError("token index outside vocabulary")
        backend = backend or Backend("fp32")
        chunk = chunk or self.chunk
        if self.arm == ARM_CRA:
            # Discrete ordered-pair selection is sensitive to FP reduction
            # order.  A fixed execution chunk keeps the CRA state trajectory and
            # the selected pairs reproducible across callers; 256 is also the
            # measured best throughput/memory point.
            chunk = 256
        layout = segment_layout(
            segments, need_prefix_mask=self.arm == ARM_CRA
        )
        valid = layout.valid
        batch, length = tokens.shape
        width = self.config.width

        offsets = (
            torch.arange(batch, device=segments.device) * length
        ).unsqueeze(-1)
        embedded = F.embedding(tokens, self.embedding.weight)
        states = embedded.reshape(-1, width)[
            (layout.order + offsets).reshape(-1)
        ]
        states = states * valid.reshape(-1).unsqueeze(-1).to(states.dtype)
        states = states.reshape(batch, length, width)

        ledgers: list[list[Any]] | None = (
            [[] for _ in range(batch)] if record_pairs and not record_trajectory else None
        )
        self.trajectory = [] if record_trajectory else None
        cra_index = 0
        if replay_trajectory is not None:
            expected = len(
                [block for block in range(1, self.config.blocks + 1)
                 if is_cra_block(self.config, self.arm, block)]
            )
            if len(replay_trajectory) != expected:
                raise ValueError("replay trajectory does not match CRA layer count")
        for number in range(1, self.config.blocks + 1):
            block: _Block = getattr(self.block, str(number))
            forced_rounds = (
                replay_trajectory[cra_index]
                if replay_trajectory is not None and block.cra
                else None
            )
            for _execution in range(executions(self.config, self.arm, number)):
                if activation_checkpointing and not (
                    record_pairs or record_trajectory
                ) and forced_rounds is None:
                    states = torch.utils.checkpoint.checkpoint(
                        self._checked_block,
                        block,
                        states,
                        layout,
                        backend,
                        self.config,
                        chunk,
                        use_reentrant=False,
                    )
                    round_tensors = None
                else:
                    states, round_tensors = block.run(
                        states,
                        layout,
                        backend,
                        self.config,
                        record_pairs=record_pairs or record_trajectory,
                        chunk=chunk,
                        forced_rounds=forced_rounds,
                    )
                if record_trajectory and round_tensors:
                    assert self.trajectory is not None
                    self.trajectory.append(round_tensors)
                if ledgers is not None and round_tensors:
                    for sample in range(batch):
                        ledgers[sample].append(round_tensors)
            if block.cra:
                cra_index += 1

        normalized = rms_norm(states, self.final_norm)
        logits = backend.linear(self.embedding.weight, normalized)
        scatter_index = (layout.inverse + offsets).reshape(-1)
        logits = logits.reshape(-1, self.config.vocab)[scatter_index].reshape(
            batch, length, self.config.vocab
        )
        logits = torch.where(
            segments.unsqueeze(-1) >= 0, logits, torch.zeros_like(logits)
        )
        if ledgers is not None:
            ledgers = self._ledger_to_reference_order(ledgers, layout)
        return logits, ledgers

    def _checked_block(
        self,
        block: "_Block",
        states: torch.Tensor,
        layout: SegmentLayout,
        backend: Backend,
        config: ModelConfig,
        chunk: int,
    ) -> torch.Tensor:
        new_states, _ = block.run(
            states,
            layout,
            backend,
            config,
            record_pairs=False,
            chunk=chunk,
        )
        return new_states

    def _ledger_to_reference_order(
        self, ledgers: list[list[Any]], layout: SegmentLayout
    ) -> list[list[Any]]:
        """Flatten block/round tensors into the oracle's per-sample reads.

        Order: block (selected, ascending) -> valid row -> head -> round -> slot.
        """

        output: list[list[Any]] = []
        batch, length = layout.order.shape
        valid = layout.valid
        for sample in range(batch):
            reads: list[list[tuple[int, int]]] = []
            for round_tensors in ledgers[sample]:
                for row in range(length):
                    sorted_row = int(layout.inverse[sample, row])
                    if not bool(valid[sample, sorted_row]):
                        continue
                    for head in range(self.config.heads):
                        for tensor in round_tensors:
                            for slot in range(self.config.slots):
                                pairs = tensor[sample, sorted_row, head, slot]
                                reads.append(
                                    [
                                        (int(left), int(right))
                                        for left, right in pairs.tolist()
                                        if int(left) >= 0
                                    ]
                                )
            output.append(reads)
        return output


# ---------------------------------------------------------------------------
# targets and loss
# ---------------------------------------------------------------------------


def causal_targets(tokens: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
    """Next-token labels within each packed segment; ``-1`` marks no label."""

    batch, length = tokens.shape
    labels = torch.full_like(tokens, -1)
    for sample in range(batch):
        next_by_segment: dict[int, int] = {}
        for index in range(length - 1, -1, -1):
            segment = int(segments[sample, index])
            if segment < 0:
                continue
            token = int(tokens[sample, index])
            if segment in next_by_segment:
                labels[sample, index] = next_by_segment[segment]
            next_by_segment[segment] = token
    if not bool((labels >= 0).any()):
        raise ValueError("batch without next-token targets")
    return labels


def causal_targets_packed(tokens: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
    """Vectorized next-token labels for contiguous packed segments.

    Valid for rows produced by ``PackedStream`` where each segment occupies a
    contiguous token run.  Arbitrary interleaved segment ids still use
    ``causal_targets``.
    """

    labels = torch.full_like(tokens, -1)
    if tokens.shape[1] > 1:
        same = segments[:, 1:] == segments[:, :-1]
        same = same & (segments[:, 1:] >= 0)
        labels[:, :-1] = torch.where(same, tokens[:, 1:], torch.full_like(tokens[:, 1:], -1))
    return labels


def causal_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1)
    mask = flat_labels >= 0
    return F.cross_entropy(flat_logits[mask], flat_labels[mask], reduction="mean")
