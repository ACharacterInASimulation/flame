"""Streaming cumulative classifier for label-only Prefix-LM training on CUDA."""
import torch
import triton
import triton.language as tl

# A program only holds its current token x vocabulary tile of logits. The
# gradient GEMMs share a bounded scratch buffer for a stripe of the vocabulary.
_TILE = 64
_STRIPE = 8192


@triton.jit
def _increment(X, W, t, v, r, T, V: tl.constexpr, K: tl.constexpr):
    # Match the original BF16 BMM output before the FP32 prefix scan.
    col = r * 64 + tl.arange(0, 64)
    x = tl.load(X + t[:, None] * (K * 64) + col[None, :], t[:, None] < T, other=0.)
    w = tl.load(W + v[:, None] * (K * 64) + col[None, :], v[:, None] < V, other=0.)
    return tl.dot(x, tl.trans(w)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _partial_lse(X, W, Stats, T, V: tl.constexpr, K: tl.constexpr,
                 M: tl.constexpr, N: tl.constexpr, GROUP: tl.constexpr):
    """Project disjoint 64-channel blocks and reduce each prefix in registers."""
    t = tl.program_id(0) * M + tl.arange(0, M)
    tile = tl.program_id(1)
    v = tile * N + tl.arange(0, N)
    b = tl.arange(0, 64)
    z = tl.full((M, N), 0., tl.float32)
    for start in range(0, K, GROUP):
        if GROUP == 1:
            z += _increment(X, W, t, v, start, T, V, K)
            values = tl.where(v[None, :] < V, z, -float("inf"))
            maximum = tl.max(values, 1)
            lse = maximum + tl.log(tl.sum(tl.exp(values - maximum[:, None]), 1))
            tl.store(Stats + (start * T + t) * tl.cdiv(V, N) + tile, lse, t < T)
        else:
            # Independent batched dots, then a parallel scan within the group.
            r = start + tl.arange(0, GROUP)
            offsets = r[:, None, None] * 64 + b[None, None, :]
            x = tl.load(X + t[None, :, None] * (K * 64) + offsets, t[None, :, None] < T, other=0.)
            w = tl.load(W + v[None, :, None] * (K * 64) + offsets, v[None, :, None] < V, other=0.)
            parts = tl.dot(x, tl.permute(w, (0, 2, 1))).to(tl.bfloat16).to(tl.float32)
            prefixes = tl.cumsum(parts, 0) + z[None, :, :]
            z = tl.sum(tl.where((r == start + GROUP - 1)[:, None, None], prefixes, 0.), 0)
            values = tl.where(v[None, None, :] < V, prefixes, -float("inf"))
            maximum = tl.max(values, 2)
            lse = maximum + tl.log(tl.sum(tl.exp(values - maximum[:, :, None]), 2))
            tl.store(Stats + (r[:, None] * T + t[None, :]) * tl.cdiv(V, N) + tile, lse, t[None, :] < T)


@triton.jit
def _finish(Stats, X, Gold, Scale, LSE, Loss, T, K: tl.constexpr, TILES: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    t, r = row % T, row // T
    i = tl.arange(0, B)
    partial = tl.load(Stats + row * TILES + i, i < TILES, other=-float("inf"))
    maximum = tl.max(partial, 0)
    lse = maximum + tl.log(tl.sum(tl.exp(partial - maximum), 0))
    tl.store(LSE + row, lse)

    # The target logit increment for block r occurs in K-r cross-entropies.
    offset = (t * K + r) * 64 + tl.arange(0, 64)
    x = tl.load(X + offset).to(tl.float32)
    w = tl.load(Gold + offset).to(tl.float32)
    loss = lse - (K - r) * tl.sum(x * w, 0).to(tl.bfloat16).to(tl.float32)
    tl.store(Loss + row, loss * tl.load(Scale + t))


@triton.jit
def _grad_stripe(X, W, LSE, Labels, Scale, G, T, start, V: tl.constexpr,
                 K: tl.constexpr, S: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    """Recompute the widest logits, then undo one block per reverse step."""
    t = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    v = start + j
    label = tl.load(Labels + t, t < T, other=-1)
    scale = tl.load(Scale + t, t < T, other=0.)
    z = tl.full((M, N), 0., tl.float32)
    for r in range(K):
        z += _increment(X, W, t, v, r, T, V, K)
    grad = tl.full((M, N), 0., tl.float32)
    for i in range(K):
        r = K - 1 - i
        lse = tl.load(LSE + r * T + t, t < T, other=0.)
        grad += tl.exp(z - lse[:, None]) - (v[None, :] == label[:, None]).to(tl.float32)
        z -= _increment(X, W, t, v, r, T, V, K)
        g = (grad * scale[:, None]).to(tl.bfloat16)
        tl.store(G + (r * T + t[:, None]) * S + j[None, :], g, (t[:, None] < T) & (j[None, :] < S))


def _accumulate(out, a, b):
    # Older PyTorch releases round the GEMM result before FP32 accumulation.
    if hasattr(torch.ops.aten.baddbmm, "dtype"):
        torch.baddbmm(out, a, b, out_dtype=torch.float32, out=out)
    else:
        out.add_(torch.bmm(a, b))


def streaming_ce(x, weight, labels, scale, dw, parallel):
    """Consume one BF16 chunk. No full vocabulary logits or probabilities leave the kernel.

    The derivative for block r sums p_i - one_hot(y) over all i >= r. Use this
    suffix for both matrix gradients before reusing scratch for the next stripe.
    """
    tokens, h = x.shape
    k, vocab = h // 64, weight.size(0)
    group = 2 if parallel else 1
    m = 32 if parallel else 64
    tiles = triton.cdiv(vocab, _TILE)
    stats = x.new_empty((k * tokens, tiles), dtype=torch.float32)
    lse = stats.new_empty(k * tokens)
    loss = torch.empty_like(lse)
    with torch.cuda.device(x.device):
        _partial_lse[(triton.cdiv(tokens, m), tiles)](
            x, weight, stats, tokens, vocab, k, m, _TILE, group, num_stages=2 if parallel else 3,
        )
        _finish[(k * tokens,)](stats, x, weight.index_select(0, labels), scale, lse, loss, tokens, k,
                               tiles, triton.next_power_of_2(tiles))
        del stats
        if dw is None:
            return loss.sum(), None

        dx = torch.zeros_like(x, dtype=torch.float32)
        features = x.view(tokens, k, 64).transpose(0, 1)
        weights = weight.view(vocab, k, 64).transpose(0, 1)
        dx_blocks = dx.view(tokens, k, 64).transpose(0, 1)
        dw_blocks = dw.view(vocab, k, 64).transpose(0, 1)
        stripe = min(_STRIPE, triton.cdiv(vocab, 2 * _TILE) * _TILE)
        for start in range(0, vocab, stripe):
            size = min(stripe, vocab - start)
            sl = slice(start, start + size)
            grad = x.new_empty(k, tokens, size)
            _grad_stripe[(triton.cdiv(tokens, 32), triton.cdiv(size, _TILE))](
                x, weight, lse, labels, scale, grad, tokens, start, vocab, k, size, 32, _TILE, num_warps=4,
            )
            _accumulate(dx_blocks, grad, weights[:, sl])
            _accumulate(dw_blocks[:, sl], grad.transpose(1, 2), features)
            del grad
    return loss.sum(), dx
