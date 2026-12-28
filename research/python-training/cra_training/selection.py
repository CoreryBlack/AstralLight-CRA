"""Exact segment layout and stable selection primitives.

The reference CRA proposal sorts endpoint scores by descending score and then
by prefix ordinal, and crosses the two shortlists by ``(left_rank + right_rank,
left_rank)``.  ``torch.topk`` does not promise the same tie-breaking, and
``torch.sort`` of a full ``[B, T, H, S, T]`` score tensor is unnecessarily
expensive.  The helpers here reproduce the reference order exactly:

* the k-th largest value is taken from ``topk`` (the multiset is well defined);
* equal-to-threshold entries are re-ranked by ordinal via a prefix count;
* the selected entries are compacted per group and sorted with a stable sort.

The result is exactly "score descending, ordinal ascending" for the scores this
implementation actually computes, without perturbing values or thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SegmentLayout:
    """Per-sample segment-major view of a packed batch.

    Positions are reordered so each segment occupies one contiguous block in
    original row order.  In that layout a legal cause prefix is exactly the
    index range ``[start[t], t]`` and ``ordinal[t] == t - start[t]``.
    """

    order: torch.Tensor  # [B, T] sorted position -> original row
    inverse: torch.Tensor  # [B, T] original row -> sorted position
    sorted_segments: torch.Tensor  # [B, T]
    ordinal: torch.Tensor  # [B, T] rank within the segment (row order)
    start: torch.Tensor  # [B, T] first sorted index of the segment
    valid: torch.Tensor  # [B, T] non-padding rows
    prefix_mask: torch.Tensor | None  # [B, T, T] key <= query and key >= segment start

    @property
    def batch(self) -> int:
        return self.order.shape[0]

    @property
    def length(self) -> int:
        return self.order.shape[1]


def segment_layout(
    segments: torch.Tensor, *, need_prefix_mask: bool = False
) -> SegmentLayout:
    """Build the segment-major layout for ``segments``.

    ``segments`` is ``[B, T]`` integer with ``-1`` for padding.  Equal segment
    ids that are separated by another segment are *one* segment in the
    reference contract (it keys projections by segment id), so grouping by id
    is exact.  Valid ids are expected to be non-negative; ``-1`` rows form a
    single inert padding group whose activations are zero.
    """

    if segments.dim() != 2:
        raise ValueError("segments must be [B, T]")
    batch, length = segments.shape
    order = torch.argsort(segments, dim=1, stable=True)
    sorted_segments = torch.gather(segments, 1, order)
    position = torch.arange(length, device=segments.device).expand(batch, length)
    change = torch.ones_like(sorted_segments, dtype=torch.bool)
    if length > 1:
        change[:, 1:] = sorted_segments[:, 1:] != sorted_segments[:, :-1]
    starts = torch.where(change, position, torch.zeros_like(position))
    start = torch.cummax(starts, dim=1).values
    ordinal = position - start
    inverse = torch.empty_like(order)
    inverse.scatter_(1, order, position)
    prefix_mask = None
    if need_prefix_mask:
        prefix_mask = (position[:, None, :] <= position[:, :, None]) & (
            position[:, None, :] >= start[:, :, None]
        )
    return SegmentLayout(
        order=order,
        inverse=inverse,
        sorted_segments=sorted_segments,
        ordinal=ordinal,
        start=start,
        valid=sorted_segments >= 0,
        prefix_mask=prefix_mask,
    )



def _packed_stable_topk(
    scores: torch.Tensor, valid: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact stable top-k via monotone float-bit keys plus the ordinal tie-break.

    Float32/BF16 scores are mapped to a totally ordered integer key, the ordinal
    is packed into the low bits, and one ``topk`` returns the exact reference
    order.  No data-dependent ``nonzero``/scatter/full sort is used.
    """

    length = scores.shape[-1]
    # +0.0 canonicalizes -0.0 without a comparison/where over the score tensor.
    scores = scores + 0.0
    if scores.dtype == torch.float32:
        bits = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sign = (bits >> 31).bool()
        key = torch.where(sign, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    elif scores.dtype == torch.bfloat16:
        bits = scores.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        sign = (bits >> 15).bool()
        key = torch.where(sign, bits ^ 0xFFFF, bits ^ 0x8000)
    else:  # pragma: no cover - dispatch guards this
        raise TypeError(f"packed top-k does not support {scores.dtype}")

    shift = max(1, (length - 1).bit_length())
    index_bits = (length - 1) - torch.arange(length, device=scores.device)
    packed = (key << shift) | index_bits
    packed = torch.where(valid, packed, torch.full_like(packed, -1))
    width = min(k, length)
    selected = torch.topk(packed, width, dim=-1, largest=True, sorted=True).values
    local = selected & ((1 << shift) - 1)
    indices = (length - 1) - local
    available = torch.clamp(valid.sum(dim=-1), max=k)
    rank_valid = torch.arange(width, device=scores.device) < available.unsqueeze(-1)
    indices = torch.where(rank_valid, indices, torch.zeros_like(indices))
    if width < k:
        padding = k - width
        indices = torch.cat(
            [
                indices,
                torch.zeros(
                    indices.shape[:-1] + (padding,),
                    dtype=indices.dtype,
                    device=indices.device,
                ),
            ],
            dim=-1,
        )
        rank_valid = torch.cat(
            [
                rank_valid,
                torch.zeros(
                    rank_valid.shape[:-1] + (padding,),
                    dtype=rank_valid.dtype,
                    device=rank_valid.device,
                ),
            ],
            dim=-1,
        )
    return indices, rank_valid


def stable_topk_desc(
    scores: torch.Tensor, valid: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the first ``k`` items by (score descending, ordinal ascending).

    ``scores`` is ``[..., T]`` and ``valid`` broadcasts to it.  Invalid entries
    must never be selected.  Returns ``(indices, rank_valid)`` with shape
    ``[..., k]``; unused ranks are zero-filled and flagged by ``rank_valid``.
    """

    if k <= 0:
        raise ValueError("k must be positive")
    if valid.shape[-len(scores.shape) :] != scores.shape:
        valid = valid.expand_as(scores)
    if scores.dtype in (torch.float32, torch.bfloat16):
        return _packed_stable_topk(scores, valid, k)
    length = scores.shape[-1]
    masked = scores.masked_fill(~valid, float("-inf"))
    width = min(k, length)
    top_values = torch.topk(masked, width, dim=-1, largest=True, sorted=True).values
    threshold = top_values[..., -1].unsqueeze(-1)

    greater = masked > threshold
    equal = masked == threshold
    count_greater = greater.sum(dim=-1)
    available = valid.sum(dim=-1)
    effective = torch.clamp(available, max=k)
    needed = torch.clamp(effective - count_greater, min=0)
    equal_rank = torch.cumsum(equal.to(torch.int64), dim=-1)
    take_equal = equal & (equal_rank <= needed.unsqueeze(-1))
    selected = greater | take_equal

    flat_selected = selected.reshape(-1)
    groups = flat_selected.numel() // length
    selected_flat = flat_selected.nonzero(as_tuple=False).squeeze(1)
    group_of = torch.div(selected_flat, length, rounding_mode="floor")
    local = selected_flat % length
    counts = selected.reshape(groups, length).sum(dim=-1)
    offsets = torch.cumsum(counts, 0) - counts
    ranks = (
        torch.arange(selected_flat.numel(), device=scores.device) - offsets[group_of]
    )

    values = torch.full(
        (groups, k), float("-inf"), dtype=scores.dtype, device=scores.device
    )
    indices = torch.zeros((groups, k), dtype=torch.int64, device=scores.device)
    destination = group_of * k + ranks
    values.view(-1).scatter_(0, destination, masked.reshape(-1)[selected_flat])
    indices.view(-1).scatter_(0, destination, local)

    sorted_order = torch.sort(values, dim=-1, descending=True, stable=True).indices
    ordered = torch.gather(indices, -1, sorted_order)
    rank_valid = torch.arange(k, device=scores.device) < counts.unsqueeze(-1)
    ordered = torch.where(rank_valid, ordered, torch.zeros_like(ordered))
    return ordered.reshape(*scores.shape[:-1], k), rank_valid.reshape(
        *scores.shape[:-1], k
    )


def pair_rank_order(shortlist: int, device: torch.device | None = None):
    """Crossed-shortlist traversal order.

    Returns ``(left_rank, right_rank)`` arrays of length ``shortlist**2`` in the
    reference order: increasing ``left_rank + right_rank`` then left rank.
    """

    keys = []
    for left in range(shortlist):
        for right in range(shortlist):
            keys.append(((left + right) * shortlist + left, left, right))
    keys.sort()
    left = torch.tensor([item[1] for item in keys], dtype=torch.int64, device=device)
    right = torch.tensor([item[2] for item in keys], dtype=torch.int64, device=device)
    return left, right
