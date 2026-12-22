"""One token-local scan for each direction of hierarchical LayerNorm."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _hierarchical_norm(
    X, W, Bias, Y, DY, Grad, T, EPS: tl.constexpr, K: tl.constexpr, R: tl.constexpr, B: tl.constexpr
):
    t = tl.program_id(0) * B + tl.arange(0, B)
    r = tl.arange(0, R)
    c = r[:, None] * 64 + tl.arange(0, 64)[None, :]
    off = t[:, None, None] * (K * 64) + c[None, :, :]
    mask = (t[:, None, None] < T) & (r[None, :, None] < K)
    x = tl.load(X + off, mask, other=0.0).to(tl.float32)
    # Same first-block shift as layers.norm_origin, including in backward.
    first = tl.load(X + t[:, None] * (K * 64) + tl.arange(0, 64)[None, :],
                    t[:, None] < T, other=0.0).to(tl.float32)
    origin = tl.maximum(tl.min(first, 1), 0.0) + tl.minimum(tl.max(first, 1), 0.0)
    x = x - origin[:, None, None]
    gamma = tl.load(W + c, r[:, None] < K, other=0.0).to(tl.float32)
    length = (r + 1) * 64
    mean = tl.cumsum(tl.sum(x, 2), 1) / length[None, :]
    var = tl.cumsum(tl.sum(x * x, 2), 1) / length[None, :] - mean * mean
    inv = tl.rsqrt(tl.maximum(var, 0.0) + EPS)
    xhat = (x - mean[:, :, None]) * inv[:, :, None]
    if DY is None:
        beta = tl.load(Bias + c, r[:, None] < K, other=0.0).to(tl.float32)
        out = xhat * gamma[None, :, :] + beta[None, :, :]
    else:
        dy = tl.load(DY + off, mask, other=0.0).to(tl.float32)
        g = dy * gamma[None, :, :] * inv[:, :, None]
        # All later prefixes' means and variances depend on this input.
        a = tl.sum(g * xhat, 2) * inv / length[None, :]
        a = tl.where(var >= 0.0, a, 0.0)
        b = tl.sum(g, 2) / length[None, :] - mean * a
        da = tl.cumsum(a, 1, reverse=True)
        db = tl.cumsum(b, 1, reverse=True)
        out = g - x * da[:, :, None] - db[:, :, None]
        p = tl.program_id(0) * (2 * K * 64) + c
        tl.store(Grad + p, tl.sum(dy * xhat, 0), r[:, None] < K)
        tl.store(Grad + p + K * 64, tl.sum(dy, 0), r[:, None] < K)
    tl.store(Y + off, out, mask)


class _HierarchicalNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, dtype):
        t, k = x.numel() // x.size(-1), x.size(-1) // 64
        r = triton.next_power_of_2(k)
        ctx.dims = t, k, r, eps
        y = torch.empty_like(x, dtype=dtype)
        with torch.cuda.device(x.device):
            _hierarchical_norm[(t,)](x, weight, bias, y, None, None, t, eps, k, r, 1, num_warps=2)
        ctx.save_for_backward(x, weight)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        t, k, r, eps = ctx.dims
        dx = torch.empty_like(x)
        groups = triton.cdiv(t, 4)
        grad = x.new_empty(groups, 2, k * 64, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _hierarchical_norm[(groups,)](x, w, None, dx, dy.contiguous(), grad, t, eps, k, r, 4, num_warps=8)
        return dx, *grad.sum(0).unbind(), None, None


def hierarchical_norm(x, weight, bias, eps, dtype):
    h = x.size(-1)
    return _HierarchicalNorm.apply(x.contiguous(), weight[:h], bias[:h], eps, dtype)
