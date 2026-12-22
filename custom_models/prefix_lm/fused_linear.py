"""CUDA projections with packed trainable weights.

K is the active width in blocks. IN and OUT are channels per block. Each
program owns one tile of the result. The forward and input-gradient programs
accumulate over just the contributing blocks, without splitting the input.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# A tile must fit wholly within one input and one output block.
TILE = 64


@triton.jit
def _row_start(r, row, IN: tl.constexpr, OUT: tl.constexpr):
    # Block r (zero based) follows 1 + ... + r tiles, then stores OUT
    # contiguous rows of length (r + 1) * IN.
    return (r * (r + 1) // 2 * OUT + row * (r + 1)) * IN


@triton.jit
def _forward(X, W, Bias, Y, tokens, K: tl.constexpr, IN: tl.constexpr, OUT: tl.constexpr,
             TM: tl.constexpr, B: tl.constexpr):
    """Y = X W^T. Each output tile reads only its input prefix."""
    tile = tl.program_id(0)
    r = tile // (OUT // B)
    t = tl.program_id(1) * TM + tl.arange(0, TM)
    out = tile * B + tl.arange(0, B)
    start = _row_start(r, out % OUT, IN, OUT)
    acc = tl.zeros((TM, B), tl.float32)
    for offset in range(0, (r + 1) * IN, B):
        col = offset + tl.arange(0, B)
        x = tl.load(X + t[:, None] * (K * IN) + col[None, :], t[:, None] < tokens, other=0.)
        w = tl.load(W + start[:, None] + col[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    if Bias is not None:
        acc += tl.load(Bias + out)[None, :]
    tl.store(Y + t[:, None] * (K * OUT) + out[None, :], acc, t[:, None] < tokens)


@triton.jit
def _input_grad(DY, W, DX, tokens, K: tl.constexpr, IN: tl.constexpr, OUT: tl.constexpr,
                TM: tl.constexpr, B: tl.constexpr):
    """dX = dY W. An input block receives contributions from its output suffix."""
    tile = tl.program_id(0)
    first = tile // (IN // B)
    t = tl.program_id(1) * TM + tl.arange(0, TM)
    col = tile * B + tl.arange(0, B)
    acc = tl.zeros((TM, B), tl.float32)
    for r in range(first, K):
        for offset in range(0, OUT, B):
            row = offset + tl.arange(0, B)
            start = _row_start(r, row, IN, OUT)
            dy = tl.load(DY + t[:, None] * (K * OUT) + r * OUT + row[None, :], t[:, None] < tokens, other=0.)
            w = tl.load(W + start[:, None] + col[None, :])
            acc = tl.dot(dy, w, acc)
    tl.store(DX + t[:, None] * (K * IN) + col[None, :], acc, t[:, None] < tokens)


@triton.jit
def _weight_grad(X, DY, DW, tokens, K: tl.constexpr, IN: tl.constexpr, OUT: tl.constexpr, B: tl.constexpr):
    """Write only the lower blocks of dY^T X, directly in checkpoint order."""
    r = tl.program_id(0) // (OUT // B)
    if tl.program_id(1) // (IN // B) > r:
        return
    out = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.zeros((B, B), tl.float32)
    for offset in range(0, tokens, B):
        t = offset + tl.arange(0, B)
        dy = tl.load(DY + t[:, None] * (K * OUT) + out[None, :], t[:, None] < tokens, other=0.)
        x = tl.load(X + t[:, None] * (K * IN) + col[None, :], t[:, None] < tokens, other=0.)
        acc = tl.dot(tl.trans(dy), x, acc)
    start = _row_start(r, out % OUT, IN, OUT)
    tl.store(DW + start[:, None] + col[None, :], acc)


class _PackedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, in_block, out_block):
        tokens, channels = x.shape
        k = channels // in_block
        tm = 16 if tokens <= 16 else 128
        y = x.new_empty(tokens, k * out_block)
        grid = (k * out_block // TILE, triton.cdiv(tokens, tm))
        with torch.cuda.device(x.device):
            _forward[grid](x, w, bias, y, tokens, k, in_block, out_block, tm, TILE, num_stages=3)
        ctx.save_for_backward(x, w)
        ctx.dims = tokens, k, in_block, out_block, tm
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        tokens, k, in_block, out_block, tm = ctx.dims
        dy = dy.contiguous()
        dx = dw = None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                dx = torch.empty_like(x)
                grid = (k * in_block // TILE, triton.cdiv(tokens, tm))
                _input_grad[grid](dy, w, dx, tokens, k, in_block, out_block, tm, TILE, num_stages=3)
            if ctx.needs_input_grad[1]:
                dw = torch.empty_like(w)
                grid = (k * out_block // TILE, k * in_block // TILE)
                _weight_grad[grid](x, dy, dw, tokens, k, in_block, out_block, TILE, num_stages=3)
        db = dy.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None, None


def packed_linear(x, weight, bias, in_block, out_block, dtype):
    """Keep casts in the PyTorch graph so FP32 master parameters get FP32 gradients."""
    features = x.reshape(-1, x.size(-1)).to(dtype).contiguous()
    w = weight.to(dtype).contiguous()
    b = bias.to(dtype).contiguous() if bias is not None else None
    y = _PackedLinear.apply(features, w, b, in_block, out_block)
    return y.view(*x.shape[:-1], y.size(-1))


@triton.jit
def _convert_weight(Packed, Dense, K: tl.constexpr, IN: tl.constexpr, OUT: tl.constexpr,
                    PACK: tl.constexpr, B: tl.constexpr):
    off = tl.program_id(0) * B + tl.arange(0, B)
    row, col = off // (K * IN), off % (K * IN)
    r = row // OUT
    lower = (col < (r + 1) * IN) & (row < K * OUT)
    pos = _row_start(r, row % OUT, IN, OUT) + col
    if PACK:
        grad = tl.load(Dense + off, lower, other=0.)
        tl.store(Packed + pos, grad, lower)
    else:
        w = tl.load(Packed + pos, lower, other=0.)
        tl.store(Dense + off, w, row < K * OUT)


class _UnpackWeight(torch.autograd.Function):
    """Use a temporary zero-filled upper triangle for the full-width training GEMMs."""

    @staticmethod
    def forward(ctx, weight, k, in_block, out_block, dtype):
        ctx.dims = k, in_block, out_block
        ctx.dtype = weight.dtype
        dense = weight.new_empty((k * out_block, k * in_block), dtype=dtype)
        with torch.cuda.device(weight.device):
            _convert_weight[(triton.cdiv(dense.numel(), 1024),)](weight, dense, k, in_block, out_block, False, 1024)
        return dense

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        k, in_block, out_block = ctx.dims
        packed = grad.new_empty((k * (k + 1) // 2, in_block * out_block), dtype=ctx.dtype)
        with torch.cuda.device(grad.device):
            _convert_weight[(triton.cdiv(grad.numel(), 1024),)](packed, grad.contiguous(), k, in_block, out_block, True, 1024)
        return packed, None, None, None, None


def cublas_linear(x, weight, bias, in_block, out_block, dtype):
    k = x.size(-1) // in_block
    # One head already stores a dense matrix. No triangular unpack/repack kernels needed.
    if k == 1:
        dense = weight.view(out_block, in_block).to(dtype)
    else:
        dense = _UnpackWeight.apply(weight.contiguous(), k, in_block, out_block, dtype)
    return torch.nn.functional.linear(x, dense, bias.to(dtype) if bias is not None else None)
