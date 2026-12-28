"""Explicit experimental execution modes for the FlashCRA study."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .model import Backend, ThreeArmDecoder

VARIANTS = {
    "scores": {"scores"},
    "tiled": {"tiled"},
    "pairs": {"pairs"},
    "scatter": {"scatter"},
    "remat": {"remat"},
    "online": {"online"},
    "split-vjp": {"split-vjp"},
    "dense-sdpa": {"dense-sdpa"},
    "dense-sdpa-math": {"dense-sdpa-math"},
    "combined": {"scores", "pairs", "scatter"},
    "combined-remat": {"scores", "pairs", "scatter", "remat"},
    "combined-split": {"scores", "pairs", "scatter", "split-vjp"},
    "combined-split-all": {"scores", "pairs", "scatter", "split-vjp", "dense-vjp"},
    "combined-memory": {"scores", "pairs", "scatter", "split-vjp", "dense-vjp", "relation-remat"},
    "strict-remat": {"scores", "pairs", "scatter", "remat", "dense-remat"},
    "strict-memory": {"scores", "pairs", "scatter", "remat", "dense-remat", "relation-remat"},
    "tiled-combined": {"tiled", "pairs", "scatter"},
    "tc-selection": {"scores", "pairs"},
    "p3-remat": {"p3-remat"},
}


def _position_eager(backend, q, k, v, mask):
    scores = backend.einsum("bqhsd,bthd->bqhst", q, k) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores.masked_fill(~mask[:, :, None, None, :], float("-inf")), dim=-1)
    return backend.einsum("bqhst,bhtk->bqhsk", weights, v)


def _position_sdpa(backend, query, key, values, mask):
    batch, count, heads, slots, width = query.shape
    q = query.permute(0, 2, 1, 3, 4).reshape(batch, heads, count * slots, width)
    k = key.permute(0, 2, 1, 3)
    mask = mask.repeat_interleave(slots, dim=1)
    # Efficient SDPA requires the bias strides to be divisible by eight.
    pad = (-mask.shape[-1]) % 8
    if pad:
        mask = F.pad(mask, (0, pad))[..., :mask.shape[-1]]
    with backend.math_mode(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        read = F.scaled_dot_product_attention(q, k, values, attn_mask=mask[:, None])
    return read.reshape(batch, heads, count, slots, width).permute(0, 2, 1, 3, 4)


class _PositionVJP(torch.autograd.Function):
    """Frozen position forward; recompute the analytic adjoint through SDPA.

    Only position Q/K/V and the mask are saved. No relation scores or index
    selection are recomputed during backward. This is not a bitwise VJP claim.
    """

    @staticmethod
    def forward(ctx, backend, query, key, values, mask):
        ctx.backend = backend
        ctx.save_for_backward(query, key, values, mask)
        return _position_eager(backend, query, key, values, mask)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_read):
        query, key, values, mask = ctx.saved_tensors
        with torch.enable_grad(), ctx.backend.math_mode():
            inputs = tuple(t.detach().requires_grad_(True) for t in (query, key, values))
            read = _position_sdpa(ctx.backend, *inputs, mask)
            grads = torch.autograd.grad(read, inputs, grad_read)
        return None, *grads, None


def _dense_eager(backend, q, k, v, mask):
    scores = backend.matmul(q, k) / math.sqrt(q.shape[-1])
    probabilities = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    return backend.matmul(probabilities, v)


class _DenseVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, q, k, v, mask):
        ctx.backend = backend
        ctx.save_for_backward(q, k, v, mask)
        return _dense_eager(backend, q, k, v, mask)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_read):
        q, k, v, mask = ctx.saved_tensors
        with torch.enable_grad(), ctx.backend.math_mode():
            inputs = tuple(t.detach().requires_grad_(True) for t in (q, k, v))
            read = _dense_sdpa(ctx.backend, *inputs, mask)
            grads = torch.autograd.grad(read, inputs, grad_read)
        return None, *grads, None


def _dense_sdpa(backend, q, k, v, mask):
    kind = SDPBackend.MATH if "dense-sdpa-math" in backend.flash else SDPBackend.EFFICIENT_ATTENTION
    pad = (-mask.shape[-1]) % 8
    if pad:
        mask = F.pad(mask, (0, pad))[..., :mask.shape[-1]]
    with backend.math_mode(), sdpa_kernel(kind):
        return F.scaled_dot_product_attention(q, k.transpose(-1, -2), v, attn_mask=mask)


class FlashBackend(Backend):
    def __init__(self, spec, variant):
        super().__init__(spec)
        self.flash = VARIANTS[variant]

    def endpoints(self, left, right, query, starts, begin, k):
        from .flashcra_triton import select_scores, tiled_endpoint

        def select(endpoint):
            if "tiled" in self.flash:
                return tiled_endpoint(endpoint, query, starts, begin, k)
            scores = self.selection_einsum("btha,bqhsa->bqhst", endpoint, query)
            return select_scores(scores, starts, begin, k)

        return (*select(left), *select(right))

    def pairs(self, left, right, left_ok, right_ok, ranks_left, ranks_right, cap):
        from .flashcra_triton import ordered_pairs

        return ordered_pairs(left, right, left_ok, right_ok, ranks_left, ranks_right, cap)

    def dense_read(self, q, k, v, mask):
        if "dense-remat" in self.flash:
            return checkpoint(_dense_eager, self, q, k, v, mask,
                              use_reentrant=False, preserve_rng_state=False)
        if "dense-vjp" in self.flash:
            return _DenseVJP.apply(self, q, k, v, mask)
        return _dense_sdpa(self, q, k, v, mask)

    def position_read(self, query, key, values, mask):
        if "online" in self.flash:
            return _position_sdpa(self, query, key, values, mask)
        if "split-vjp" in self.flash:
            return _PositionVJP.apply(self, query, key, values, mask)
        return checkpoint(_position_eager, self, query, key, values, mask,
                          use_reentrant=False, preserve_rng_state=False)


class FlashDecoder(ThreeArmDecoder):
    def __init__(self, config, arm, variant, rescore_beta=0.0):
        super().__init__(config, arm, rescore_beta=rescore_beta)
        self.variant = variant

    def forward(self, tokens, segments, *, backend=None, **kwargs):
        if kwargs.get("activation_checkpointing"):
            raise ValueError("FlashCRA uses local rematerialization; block checkpointing would rerun selection")
        backend = backend or Backend("fp32")
        if self.variant == "p3-remat":
            if backend.spec.selection != "replay" or kwargs.get("replay_trajectory") is None:
                raise ValueError("p3-remat requires a P3 policy and an FP32 trajectory")
        elif self.variant == "tc-selection":
            if backend.policy not in ("fp32", "tf32", "bf16_tc"):
                raise ValueError("unverified precision policy for FlashCRA selection")
        elif backend.policy != "fp32" or torch.is_autocast_enabled(tokens.device.type):
            raise ValueError("FlashCRA candidates are restricted to non-autocast FP32")
        if tokens.device.type != "cuda" and VARIANTS[self.variant] - {"scatter", "remat", "dense-sdpa-math"}:
            raise ValueError("this FlashCRA candidate requires CUDA")
        return super().forward(tokens, segments, backend=FlashBackend(backend.spec, self.variant), **kwargs)


def make_model(config, arm, variant, rescore_beta=0.0):
    if variant not in VARIANTS:
        raise ValueError(f"unknown FlashCRA variant {variant!r}")
    if (arm == "C0") == variant.startswith("dense-sdpa"):
        raise ValueError(f"FlashCRA variant {variant!r} does not apply to {arm}")
    return FlashDecoder(config, arm, variant, rescore_beta=rescore_beta)
