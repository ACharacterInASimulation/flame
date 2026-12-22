"""Prefix-wise depth mixing without stacking the residual history.

One forward program owns a token, across P source slots and R width slots.
L and K are the actual source and width counts. Only the source axis is
softmaxed. The width scans operate on 64-channel block reductions.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _read(Sources, src, off, mask, P: tl.constexpr):
    # The embedding can be FP32 while all other sources are BF16.
    ptr = Sources[1] + src * 0
    for i in tl.static_range(2, P):
        ptr = tl.where(src == i, Sources[i], ptr)
    ptr = tl.multiple_of(ptr, 16)
    vs = tl.load(ptr[:, None, None] + off[None, :, :], mask & (src[:, None, None] > 0), other=0.0).to(tl.float32)
    emb = tl.load(Sources[0] + off[None, :, :], mask & (src[:, None, None] == 0), other=0.0).to(tl.float32)
    return vs + emb


@triton.jit(do_not_specialize=["L"])
def _mix_forward(Sources, Q, Y, Stats, L, K: tl.constexpr, P: tl.constexpr, R: tl.constexpr, EPS: tl.constexpr):
    t = tl.program_id(0)
    src = tl.arange(0, P)
    r = tl.arange(0, R)
    c = r[:, None] * 64 + tl.arange(0, 64)[None, :]
    mask = (src[:, None, None] < L) & (r[None, :, None] < K)
    off = t * (K * 64) + c
    v = _read(Sources, src, off, mask, P)
    q = tl.load(Q + c, r[:, None] < K, other=0.0).to(tl.float32)
    dots = tl.cumsum(tl.sum(v * q[None, :, :], 2), 1)
    sq = tl.cumsum(tl.sum(v * v, 2), 1)
    n = (r + 1) * 64
    inv = tl.rsqrt(sq / n[None, :] + EPS)
    score = dots * inv
    logits = tl.where(src[:, None] < L, score, -float("inf"))
    p = tl.exp(logits - tl.max(logits, 0)[None, :])
    p = p / tl.sum(p, 0)[None, :]
    y = tl.sum(p[:, :, None] * v, 0)
    tl.store(Y + off, y, r[:, None] < K)
    if Stats is not None:
        o = ((t * L + src[:, None]) * 3) * K + r[None, :]
        live = (src[:, None] < L) & (r[None, :] < K)
        tl.store(Stats + o, p, live)
        tl.store(Stats + o + K, inv, live)
        tl.store(Stats + o + 2 * K, score * inv * inv / n[None, :], live)


@triton.jit(do_not_specialize=["L"])
def _mix_backward(
    Sources, Q, Y, Stats, DY, Later, DEmb, DV, DQ, T, L, K: tl.constexpr, P: tl.constexpr, R: tl.constexpr, B: tl.constexpr
):
    # Adjacent programs share the token's output and gradient in cache.
    groups = tl.cdiv(L, B)
    t = tl.program_id(0) // groups
    group = tl.program_id(0) % groups
    src = group * B + tl.arange(0, B)
    r = tl.arange(0, R)
    c = r[:, None] * 64 + tl.arange(0, 64)[None, :]
    mask = (src[:, None, None] < L) & (r[None, :, None] < K)
    off = t * (K * 64) + c
    v = _read(Sources, src, off, mask, P)
    q = tl.load(Q + c, r[:, None] < K, other=0.0).to(tl.float32)
    y = tl.load(Y + off, r[:, None] < K, other=0.0).to(tl.float32)
    dy = tl.load(DY + off, r[:, None] < K, other=0.0).to(tl.float32)
    o = ((t * L + src[:, None]) * 3) * K + r[None, :]
    live = (src[:, None] < L) & (r[None, :] < K)
    p = tl.load(Stats + o, live, other=0.0)
    inv = tl.load(Stats + o + K, live, other=0.0)
    corr = tl.load(Stats + o + 2 * K, live, other=0.0)
    # Softmax over depth gives p_j * <dy, v_j - y> at each block.
    # An input block affects every subsequent prefix dot and RMS denominator.
    ds = p * tl.sum((v - y[None, :, :]) * dy[None, :, :], 2)
    a = tl.cumsum(ds * inv, 1, reverse=True)
    b = tl.cumsum(ds * corr, 1, reverse=True)
    dv = p[:, :, None] * dy[None, :, :] + a[:, :, None] * q[None, :, :] - b[:, :, None] * v
    if Later is not None:
        dv += _read(Later, src, off, mask, P)
    dq = tl.sum(a[:, :, None] * v, 0)
    tl.store(DEmb + off[None, :, :] + src[:, None, None] * 0, dv, mask & (src[:, None, None] == 0))
    tl.store(DV + (src[:, None, None] - 1) * (T * K * 64) + off[None, :, :], dv, mask & (src[:, None, None] > 0))
    tl.store(DQ + group * (T * K * 64) + off, dq, r[:, None] < K)


def _padded(sources, slots):
    # Share one compilation across different source counts in a power-of-two bucket.
    return sources + (sources[-1],) * (slots - len(sources))


class _PrefixMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, eps, carry, *sources):
        length, k = len(sources), query.size(0)
        tokens = sources[0].numel() // (k * 64)
        p, r = max(4, triton.next_power_of_2(length)), triton.next_power_of_2(k)
        y = torch.empty_like(sources[0], dtype=torch.float32)
        stats = None
        if any(ctx.needs_input_grad):
            stats = y.new_empty(tokens, length, 3, k)
        with torch.cuda.device(query.device):
            _mix_forward[(tokens,)](_padded(sources, p), query, y, stats, length, k, p, r, eps, num_warps=p // 2)
        ctx.save_for_backward(query, y, stats, *sources)
        ctx.dims = tokens, length, k, p, r
        ctx.set_materialize_grads(False)
        # The next reader uses these same tensors. Identity outputs route their
        # incoming gradients through this backward instead of separate adds.
        result = y.to(sources[0].dtype)
        return (result, *sources) if carry else result

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, *later):
        if dy is None:
            return None, None, None, *later
        query, y, stats, *sources = ctx.saved_tensors
        tokens, length, k, p, r = ctx.dims
        block = min(p, 8)
        groups = triton.cdiv(length, block)
        de = torch.empty_like(sources[0])
        dv = sources[1].new_empty(length - 1, *y.shape)
        dq = y.new_empty(groups, tokens, k, 64)
        fuse_add = later and all(g is not None and g.is_contiguous() and g.storage_offset() % 16 == 0 for g in later)
        with torch.cuda.device(query.device):
            _mix_backward[(tokens * groups,)](
                _padded(tuple(sources), p),
                query,
                y,
                stats,
                dy.contiguous(),
                _padded(later, p) if fuse_add else None,
                de,
                dv,
                dq,
                tokens,
                length,
                k,
                p,
                r,
                block,
                num_warps=block if fuse_add else 4,
            )
        grads = (de, *dv.unbind())
        if later and not fuse_add:
            grads = tuple(d if g is None else d + g for d, g in zip(grads, later))
        return dq.sum((0, 1)).to(query.dtype), None, None, *grads


def mix(query, sources, eps, carry):
    return _PrefixMix.apply(query, eps, carry, *sources)
