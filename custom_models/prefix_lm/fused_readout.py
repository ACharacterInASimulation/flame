"""CUDA BF16 fast path for the shared classifier. Loaded lazily by readout.py."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partials(Parts, Max, Den, Moment, T, V: tl.constexpr, VP: tl.constexpr,
              K: tl.constexpr, HSD: tl.constexpr, B: tl.constexpr):
    """Scan widths in registers, emitting only per-vocabulary-tile statistics."""
    tile, token = tl.program_id(0), tl.program_id(1)
    cols = tile * B + tl.arange(0, B)
    z = tl.full((B,), 0.0, tl.float32)
    for r in range(K):
        row = r * T + token
        delta = tl.load(Parts + row * VP + cols, cols < V, other=0).to(tl.float32)
        z += delta
        masked = tl.where(cols < V, z, -float("inf"))
        maximum = tl.max(masked, 0)
        p = tl.exp(masked - maximum)
        index = row * tl.cdiv(V, B) + tile
        tl.store(Max + index, maximum)
        tl.store(Den + index, tl.sum(p, 0))
        if HSD:
            tl.store(Moment + index, tl.sum(p * delta, 0))


@triton.jit
def _reduce(Max, Den, Moment, Gold, Scale, LSE, Loss, T, K: tl.constexpr, N: tl.constexpr,
            HSD: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    r = row // T
    idx = tl.arange(0, B)
    pos = row * N + idx
    maxima = tl.load(Max + pos, idx < N, other=-float("inf"))
    largest = tl.max(maxima, 0)
    coeff = tl.exp(maxima - largest)
    den = tl.sum(coeff * tl.load(Den + pos, idx < N, other=0.0), 0)
    lse = largest + tl.log(den)
    tl.store(LSE + row, lse)
    gold = tl.load(Gold + row).to(tl.float32)
    if HSD:
        # CE_K + sum KL(p_r || p_{r-1}) telescopes to
        # log Z_1 + sum_{r>1} E_{p_r}[delta_r] - sum_r delta_r[y].
        moment = tl.sum(coeff * tl.load(Moment + pos, idx < N, other=0.0), 0)
        loss = tl.where(r == 0, lse, moment / den) - gold
    else:
        loss = lse - (K - r) * gold
    tl.store(Loss + row, loss * tl.load(Scale + row % T))


@triton.jit
def _grad(Parts, LSE, Labels, Scale, T, V: tl.constexpr, VP: tl.constexpr,
          K: tl.constexpr, HSD: tl.constexpr, B: tl.constexpr):
    """Overwrite the temporary increments with their gradients, in place."""
    cols = tl.program_id(0) * B + tl.arange(0, B)
    token = tl.program_id(1)
    target = (cols == tl.load(Labels + token)).to(tl.float32)
    scale = tl.load(Scale + token)
    z = tl.full((B,), 0.0, tl.float32)
    if HSD:
        for r in range(K):
            row = r * T + token
            ptr = Parts + row * VP + cols
            z += tl.load(ptr, cols < V, other=0).to(tl.float32)
            grad = tl.exp(z - tl.load(LSE + row)) - target
            tl.store(ptr, tl.where(cols < V, grad * scale, 0.0), cols < VP)
    else:
        for r in range(K):
            z += tl.load(Parts + (r * T + token) * VP + cols, cols < V, other=0).to(tl.float32)
        grad = tl.full((B,), 0.0, tl.float32)
        for i in range(K):
            row = (K - 1 - i) * T + token
            ptr = Parts + row * VP + cols
            grad += tl.exp(z - tl.load(LSE + row)) - target
            z -= tl.load(ptr, cols < V, other=0).to(tl.float32)
            tl.store(ptr, tl.where(cols < V, grad * scale, 0.0), cols < VP)


def fused_chunk(parts, labels, scale, hsd, vocab):
    """Return the scalar and overwrite contiguous [width, token, vocab] increments."""
    k, tokens, padded = parts.shape
    block = 1024
    tiles = triton.cdiv(vocab, block)
    grid = (tiles, tokens)
    gold = parts[:, :, :vocab].gather(2, labels.view(1, tokens, 1).expand(k, -1, 1))
    stats = torch.empty((3 if hsd else 2, k * tokens, tiles), device=parts.device, dtype=torch.float32)
    maxima, den = stats[0], stats[1]
    moment = stats[2] if hsd else None
    lse = stats.new_empty(k * tokens)
    loss = torch.empty_like(lse)
    with torch.cuda.device(parts.device):
        _partials[grid](parts, maxima, den, moment, tokens, vocab, padded, k, hsd, block)
        _reduce[(k * tokens,)](maxima, den, moment, gold, scale, lse, loss, tokens, k,
                               tiles, hsd, triton.next_power_of_2(tiles), num_warps=1)
        _grad[grid](parts, lse, labels, scale, tokens, vocab, padded, k, hsd, block)
    return loss.sum(), parts
