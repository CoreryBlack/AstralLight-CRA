"""Hard candidate selection with a continuous read path on the chosen support."""

from math import isfinite

import torch
from torch import Tensor


def hard_indices(scores: Tensor, count: int) -> Tensor:
    if scores.ndim != 1 or count < 0:
        raise ValueError("hard selection requires 1-D scores and a nonnegative cap")
    # Caller supplies lexicographic candidate order. Stable sort makes ties explicit.
    return torch.argsort(scores.detach(), descending=True, stable=True)[:count]


def selected_logits(read: Tensor, proposal: Tensor, indices: Tensor, strength: float) -> Tensor:
    if not isfinite(strength) or strength < 0:
        raise ValueError("selector strength must be finite and nonnegative")
    if read.shape != indices.shape or read.ndim != 1 or proposal.ndim != 1:
        raise ValueError("read logits must align with one-dimensional selected indices")
    if strength == 0:
        return read
    return read + strength * proposal.index_select(0, indices)


def weighted_read(logits: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
    if logits.ndim != 1 or values.ndim != 2 or values.shape[0] != logits.numel():
        raise ValueError("read values must align with logits")
    if not logits.numel():
        return values.new_zeros(values.shape[-1]), logits
    weights = logits.softmax(0)
    return weights @ values, weights
