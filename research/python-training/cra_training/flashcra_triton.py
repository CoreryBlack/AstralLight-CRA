"""Opt-in Torch/Triton research primitives; never selected by the Eager path."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _keys(score, col, valid):
    # Normalize the sign of zero before forming a monotone unsigned float key.
    score = score.to(tl.float32)
    bits = tl.where(score == 0., 0., score).to(tl.uint32, bitcast=True)
    code = tl.where(bits >> 31 != 0, ~bits, bits ^ 0x80000000).to(tl.uint64)
    packed = (code << 32) | (0xffffffff - col.to(tl.uint64))
    return tl.where(valid, packed, tl.full((), 0, tl.uint64))


@triton.jit
def _endpoint_tile(E, Q, START, OUT,
                   ESB: tl.constexpr, EST: tl.constexpr, ESH: tl.constexpr, ESD: tl.constexpr,
                   QSB: tl.constexpr, QST: tl.constexpr, QSH: tl.constexpr,
                   QSS: tl.constexpr, QSD: tl.constexpr,
                   STB: tl.constexpr, STT: tl.constexpr,
                   BEGIN: tl.constexpr, R: tl.constexpr, COLS: tl.constexpr,
                   H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                   CT: tl.constexpr, RT: tl.constexpr, DT: tl.constexpr,
                   TOP: tl.constexpr, NT: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1) * RT + tl.arange(0, RT)
    bh = tl.program_id(2)
    b = bh // H
    h = bh % H
    pos = row // S
    slot = row % S
    col = tile * CT + tl.arange(0, CT)
    dim = tl.arange(0, DT)
    lo = tl.load(START + b * STB + (BEGIN + pos) * STT, pos < R, 0)
    legal = (pos[:, None] < R) & (col[None, :] < COLS) & (col[None, :] >= lo[:, None]) & (
        col[None, :] <= (BEGIN + pos)[:, None]
    )
    rows_valid = tl.sum(legal.to(tl.int32), 1) > 0
    cols_valid = tl.sum(legal.to(tl.int32), 0) > 0
    q = tl.load(Q + b * QSB + h * QSH + pos[:, None] * QST + slot[:, None] * QSS + dim[None, :] * QSD,
                rows_valid[:, None] & (dim[None, :] < D), 0)
    e = tl.load(E + b * ESB + h * ESH + col[None, :] * EST + dim[:, None] * ESD,
                cols_valid[None, :] & (dim[:, None] < D), 0)
    score = tl.dot(q, e, input_precision="ieee")
    key = _keys(score, col[None, :], legal)
    top = tl.topk(key, TOP)
    ordinal = tl.arange(0, TOP)
    tl.store(OUT + (((tile * tl.num_programs(2) + bh) * R * S + row[:, None]) * TOP + ordinal[None, :]),
             top, pos[:, None] < R)


@triton.jit
def _merge_tiles(TILES, INDEX, VALID, G: tl.constexpr, R: tl.constexpr, H: tl.constexpr,
                 S: tl.constexpr, TOP: tl.constexpr, NT: tl.constexpr, NTK: tl.constexpr,
                 BLOCK: tl.constexpr):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tile_rank = tl.arange(0, NTK)
    keys = tl.load(TILES + tile_rank[None, :] // TOP * G * TOP + group[:, None] * TOP +
                   tile_rank[None, :] % TOP,
                   (group[:, None] < G) & (tile_rank[None, :] < NT * TOP), 0)
    best = tl.topk(keys, TOP)
    # Tile storage is [B,H,query,slot]; expose the frozen [B,query,H,slot] order.
    b = group // (H * R * S)
    h = (group // (R * S)) % H
    pos = (group // S) % R
    slot = group % S
    dst = (((b * R + pos) * H + h) * S + slot)[:, None] * TOP + tl.arange(0, TOP)[None, :]
    index = (0xffffffff - best.to(tl.uint32)).to(tl.int64)
    tl.store(INDEX + dst, tl.where(best != 0, index, 0), group[:, None] < G)
    tl.store(VALID + dst, best != 0, group[:, None] < G)


def tiled_endpoint(endpoints, query, starts, begin, shortlist):
    """[B,T,H,D] × [B,Q,H,S,D], returns [B,Q,H,S,L] rows and validity.

    Uses IEEE FP32 arithmetic, not the same reduction order as cuBLAS. This
    candidate is deliberately experimental even when its packed top-k is exact.
    """
    batch, rows, heads, slots, dim = query.shape
    cols = endpoints.shape[1]
    if (query.device.type != "cuda" or endpoints.device != query.device or
            starts.device != query.device or query.dtype != torch.float32 or
            endpoints.dtype != torch.float32 or shortlist not in (2, 4, 8, 16, 32)):
        raise ValueError("tiled endpoint prototype requires CUDA FP32 and power-of-two shortlist")
    if endpoints.shape != (batch, cols, heads, dim) or starts.shape[0] != batch:
        raise ValueError("inconsistent endpoint/query/layout shape")
    tile_cols, tile_rows = 64, 16
    tiles = triton.cdiv(cols, tile_cols)
    groups = batch * heads * rows * slots
    workspace = torch.empty((tiles, groups, shortlist), device=query.device, dtype=torch.uint64)
    shape = (batch, rows, heads, slots, shortlist)
    indices = torch.empty(shape, device=query.device, dtype=torch.int64)
    valid = torch.empty(shape, device=query.device, dtype=torch.bool)
    _endpoint_tile[(tiles, triton.cdiv(rows * slots, tile_rows), batch * heads)](
        endpoints, query, starts, workspace, *endpoints.stride(), *query.stride(), *starts.stride(),
        begin, rows, cols, heads, slots, dim, tile_cols, tile_rows,
        max(16, triton.next_power_of_2(dim)), shortlist, tiles, num_warps=4,
    )
    _merge_tiles[(triton.cdiv(groups, 8),)](
        workspace, indices, valid, groups, rows, heads, slots, shortlist,
        tiles, triton.next_power_of_2(tiles * shortlist), 8, num_warps=4,
    )
    return indices, valid


@triton.jit
def _score_keys(SCORES, START, OUT, SB: tl.constexpr, SQ: tl.constexpr,
                SH: tl.constexpr, SS: tl.constexpr, SC: tl.constexpr,
                STB: tl.constexpr, STT: tl.constexpr,
                R: tl.constexpr, H: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
                BEGIN: tl.constexpr, G: tl.constexpr, RB: tl.constexpr,
                CB: tl.constexpr, TOP: tl.constexpr):
    group = tl.program_id(0) * RB + tl.arange(0, RB)
    tile = tl.program_id(1)
    col = tile * CB + tl.arange(0, CB)
    b = group // (H * R * S)
    h = (group // (R * S)) % H
    q = (group // S) % R
    s = group % S
    lo = tl.load(START + b * STB + (BEGIN + q) * STT, group < G, 0)
    valid = (group[:, None] < G) & (col[None, :] < C) & (col[None, :] >= lo[:, None]) & (
        col[None, :] <= (BEGIN + q)[:, None]
    )
    score = tl.load(SCORES + (b * SB + q * SQ + h * SH + s * SS)[:, None] + col[None, :] * SC,
                    valid, 0)
    best = tl.topk(_keys(score, col[None, :], valid), TOP)
    tl.store(OUT + (tile * G + group[:, None]) * TOP + tl.arange(0, TOP)[None, :],
             best, group[:, None] < G)


def select_scores(scores, starts, begin, shortlist):
    """Use the exact precomputed Eager FP32 scores; fuse bit packing and top-k."""
    batch, rows, heads, slots, cols = scores.shape
    tile_cols = 128
    tiles = triton.cdiv(cols, tile_cols)
    groups = batch * heads * rows * slots
    workspace = torch.empty((tiles, groups, shortlist), device=scores.device, dtype=torch.uint64)
    shape = (batch, rows, heads, slots, shortlist)
    indices = torch.empty(shape, device=scores.device, dtype=torch.int64)
    valid = torch.empty(shape, device=scores.device, dtype=torch.bool)
    _score_keys[(triton.cdiv(groups, 8), tiles)](
        scores, starts, workspace, *scores.stride(), *starts.stride(), rows, heads, slots,
        cols, begin, groups, 8, tile_cols, shortlist, num_warps=4,
    )
    _merge_tiles[(triton.cdiv(groups, 8),)](
        workspace, indices, valid, groups, rows, heads, slots, shortlist,
        tiles, triton.next_power_of_2(tiles * shortlist), 8, num_warps=4,
    )
    return indices, valid


@triton.jit
def _ordered_pairs(L, R, LV, RV, RL, RR, LC, RC, TAKE, OK, OL, OR,
                   G: tl.constexpr, K: tl.constexpr, RANKS: tl.constexpr,
                   CAP: tl.constexpr, TOP: tl.constexpr, RB: tl.constexpr):
    group = tl.program_id(0) * RB + tl.arange(0, RB)
    rank = tl.arange(0, K)
    rank_pos = tl.arange(0, RANKS)
    l_rank = tl.load(RL + rank_pos).to(tl.int32)
    r_rank = tl.load(RR + rank_pos).to(tl.int32)
    mask = group[:, None] < G
    l_value = tl.load(L + group[:, None] * K + l_rank[None, :], mask, 0)
    r_value = tl.load(R + group[:, None] * K + r_rank[None, :], mask, 0)
    base = group[:, None] * K
    lc = tl.sum(tl.load(LV + base + rank[None, :], mask, 0).to(tl.int32), 1)
    rc = tl.sum(tl.load(RV + base + rank[None, :], mask, 0).to(tl.int32), 1)
    valid = (l_rank[None, :] < lc[:, None]) & (r_rank[None, :] < rc[:, None]) & (l_value != r_value)
    priority = tl.where(valid, 2 * RANKS, RANKS) - rank_pos[None, :]
    best = tl.topk(priority, TOP)
    ok = best > RANKS
    take = tl.where(ok, 2 * RANKS, RANKS) - best
    l_selected = tl.gather(l_value, take, 1)
    r_selected = tl.gather(r_value, take, 1)
    output = group[:, None] * CAP + tl.arange(0, TOP)[None, :]
    store = mask & (tl.arange(0, TOP)[None, :] < CAP)
    tl.store(LC + group, lc, group < G)
    tl.store(RC + group, rc, group < G)
    tl.store(TAKE + output, take.to(tl.int64), store)
    tl.store(OK + output, ok, store)
    tl.store(OL + output, tl.where(ok, l_selected, 0), store)
    tl.store(OR + output, tl.where(ok, r_selected, 0), store)


def ordered_pairs(left, right, left_ok, right_ok, ranks_left, ranks_right, cap):
    k = left.shape[-1]
    shape = left.shape[:-1]
    groups = left.numel() // k
    counts = [torch.empty(shape, device=left.device, dtype=torch.int64) for _ in range(2)]
    take, rows_left, rows_right = [torch.empty((*shape, cap), device=left.device, dtype=torch.int64)
                                  for _ in range(3)]
    valid = torch.empty((*shape, cap), device=left.device, dtype=torch.bool)
    _ordered_pairs[(triton.cdiv(groups, 8),)](
        left.contiguous(), right.contiguous(), left_ok.contiguous(), right_ok.contiguous(),
        ranks_left, ranks_right, *counts, take, valid, rows_left, rows_right,
        groups, k, k * k, cap, triton.next_power_of_2(cap), 8, num_warps=4,
    )
    return *counts, take, valid, rows_left, rows_right
