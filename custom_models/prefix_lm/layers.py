"""Prefix-preserving primitives shared by both residual architectures."""
from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch import nn

from .attention import cached_attention, self_attention
from .rotary import rotate_qk

if find_spec("triton") is not None:
    from . import fused_linear, fused_norm
else:
    fused_linear = fused_norm = None


class TriangularLinear(nn.Module):
    """One packed parameter. Output block r reads exactly r input blocks (one-based)."""

    def __init__(self, blocks, in_block, out_block, bias=True, *, fuse=True, backend="packed",
                 init_gain=1.0, multiplier=1.0):
        super().__init__()
        self.max_blocks = blocks
        self.init_gain = init_gain
        self.multiplier = multiplier
        self.in_block = in_block
        self.out_block = out_block
        self.backend = backend
        self.fuse = (
            fuse and fused_linear is not None
            and in_block % fused_linear.TILE == 0 and out_block % fused_linear.TILE == 0
        )
        tiles = blocks * (blocks + 1) // 2
        self.weight = nn.Parameter(torch.empty(tiles, in_block * out_block))
        self.bias = nn.Parameter(torch.zeros(blocks, out_block)) if bias else None
        nn.init.normal_(self.weight, std=0.02)

    def row(self, x, index):
        """Project only one new block for incremental widening."""
        start = index * (index + 1) // 2
        w = self.weight[start:start + index + 1].view(self.out_block, -1)
        b = None if self.bias is None else self.bias[index]
        if self.multiplier == 1:
            return self._linear(x, w, b)
        return self._scale(self._linear(x, w, None), b)

    def _scale(self, y, bias):
        # Only scale Wx. The FFN down bias and its gradient keep unit gain.
        y = y * self.multiplier
        return y if bias is None else y + bias.to(y.dtype)

    @staticmethod
    def _linear(x, weight, bias):
        # A checkpoint may have low-precision parameters even when the attention
        # branch explicitly disables autocast and requests FP32 computation.
        if x.dtype == torch.float32 and weight.dtype in (torch.float16, torch.bfloat16):
            weight = weight.float()
            bias = None if bias is None else bias.float()
        return F.linear(x, weight, bias)

    def forward(self, x):
        k = x.size(-1) // self.in_block
        if x.size(-1) % self.in_block or not 1 <= k <= self.max_blocks:
            raise ValueError("Expected a whole number of active input blocks within the configured width")

        weight = self.weight[:k * (k + 1) // 2]
        bias = self.bias[:k].flatten() if self.bias is not None else None
        if self.multiplier != 1:
            return self._scale(self._project(x, weight, None, k), bias)
        return self._project(x, weight, bias, k)

    def _project(self, x, weight, bias, k):
        if self.fuse and x.is_cuda and x.device == weight.device and x.dtype != torch.float64:
            # Triton uses 32-bit offsets for activations and packed weights.
            elements = x.numel() // self.in_block * max(self.in_block, self.out_block)
            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
            if dtype in (torch.bfloat16, torch.float16) and 0 < elements < 2**31 and weight.numel() < 2**31:
                if self.backend == "cublas" and self.training and k == self.max_blocks and weight.numel() < 2**30:
                    return fused_linear.cublas_linear(x, weight, bias, self.in_block, self.out_block, dtype)
                return fused_linear.packed_linear(x, weight, bias, self.in_block, self.out_block, dtype)

        if k == 1:
            return self._linear(x, weight.view(self.out_block, self.in_block), bias)

        # Portable reference. The packed parameter is already in row-major
        # lower-triangle order, so a single scatter recovers the active matrix.
        blocks = torch.arange(k, device=x.device)
        lower = blocks[:, None, None, None] >= blocks[None, None, :, None]
        dense = weight.new_zeros(k, self.out_block, k, self.in_block)
        dense.masked_scatter_(lower, weight)
        return self._linear(x, dense.view(k * self.out_block, k * self.in_block), bias)


def accumulation_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def norm_origin(first):
    """Shift one-sided activations towards zero before subtracting raw moments.

    Every width must use the same origin. The first block is always visible.
    Mixed-sign blocks keep the original arithmetic. A constant shift has zero
    derivative through LayerNorm, so its selection needs no gradient.
    """
    low, high = torch.aminmax(first.detach(), dim=-1, keepdim=True)
    return low.clamp_min(0) + high.clamp_max(0)


class HierarchicalLayerNorm(nn.Module):
    """Normalize each block with population statistics of its whole prefix, Eq. 3."""

    def __init__(self, config, *, before_linear=False):
        super().__init__()
        self.block = config.width_block_size
        self.before_linear = before_linear
        self.fuse = config.fuse_hierarchical_norm and self.block == 64 and fused_norm is not None
        self.eps = config.norm_eps
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.bias = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, x):
        h = x.size(-1)
        if (self.fuse and x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and h % 64 == 0 and h <= min(1024, self.weight.numel()) and 0 < x.numel() < 2**30
                and self.weight.device == self.bias.device == x.device
                and self.weight.is_contiguous() and self.bias.is_contiguous()):
            # Fold the following linear's autocast into the output store.
            dtype = x.dtype
            if self.before_linear and dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
                dtype = torch.get_autocast_dtype("cuda")
            return fused_norm.hierarchical_norm(x, self.weight, self.bias, self.eps, dtype)
        u = x.to(accumulation_dtype(x))
        u = (u - norm_origin(u[..., :self.block])).unflatten(-1, (-1, self.block))
        counts = torch.arange(1, u.size(-2) + 1, dtype=u.dtype, device=x.device) * self.block
        mean = u.sum(-1).cumsum(-1) / counts
        var = (u.square().sum(-1).cumsum(-1) / counts - mean.square()).clamp_min(0)
        y = (u - mean.unsqueeze(-1)) * torch.rsqrt(var + self.eps).unsqueeze(-1)
        return (y.flatten(-2) * self.weight[:h] + self.bias[:h]).to(x.dtype)


class NestedAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = d = config.head_dim
        self.backend = config.attention_backend
        k = config.num_attention_heads
        # Storage is [Q1 K1 V1 | Q2 K2 V2 | ...], so slicing never mixes heads.
        opts = dict(bias=config.projection_bias, fuse=config.fuse_triangular_linear, backend=config.triangular_backend)
        self.qkv = TriangularLinear(k, d, 3 * d, **opts)
        self.out = TriangularLinear(k, d, d, init_gain=config.output_init_scale, **opts)

    def forward(self, x, mask, past, use_cache, rotary=None):
        # A stride-only view converts the checkpoint's head-major order to FlashAttention's packed API.
        qkv = self.qkv(x).unflatten(-1, (-1, 3, self.head_dim)).transpose(2, 3)
        qkv = rotate_qk(qkv, rotary)
        if past is None and not use_cache:
            y = self_attention(qkv, mask, self.backend)
            return self.out(y.flatten(-2)), None

        q, k, v = qkv.unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        if hasattr(past, "update"):
            k, v = past.update(k, v, self.layer_idx)
        elif past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        y = cached_attention(q, k.transpose(1, 2), v.transpose(1, 2), self.backend, mask)
        return self.out(y.flatten(-2)), (k, v) if use_cache else None


class PrefixMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        k, h, f = config.num_attention_heads, config.width_block_size, config.ffn_block_size
        opts = dict(bias=config.projection_bias, fuse=config.fuse_triangular_linear, backend=config.triangular_backend)
        self.up = TriangularLinear(k, h, f, **opts)
        # Width parameterization changes the down map. The depth reference
        # separately controls the initial scale of both residual outputs.
        expansion = f / h if config.mu_elastic_hidden else 1.0
        self.down = TriangularLinear(k, f, h, init_gain=config.output_init_scale * expansion**0.5,
                                     multiplier=1.0 / expansion, **opts)

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class PreLNBlock(nn.Module):
    """The additive path has no depth queries, source stack or residual dispatch."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.residual_scale = config.residual_scale
        self.fp32_attention = config.fp32_attention
        self.attn_norm = HierarchicalLayerNorm(config, before_linear=True)
        self.attn = NestedAttention(config, layer_idx)
        self.mlp_norm = HierarchicalLayerNorm(config, before_linear=True)
        self.mlp = PrefixMLP(config)

    def add_residual(self, x, branch):
        if self.residual_scale == 1.0:
            return x + branch
        return torch.add(x, branch, alpha=self.residual_scale)

    def forward(self, x, mask=None, past=None, use_cache=False, rotary=None):
        if self.fp32_attention:
            # Include the norm store and QKV projection. Casting after projection
            # would leave the attention scores sensitive to BF16 rounding.
            with torch.autocast(x.device.type, enabled=False):
                update, kv = self.attn(self.attn_norm(x.to(accumulation_dtype(x))), mask, past, use_cache, rotary)
            x = self.add_residual(x, update).to(x.dtype)
        else:
            update, kv = self.attn(self.attn_norm(x), mask, past, use_cache, rotary)
            x = self.add_residual(x, update)
        return self.add_residual(x, self.mlp(self.mlp_norm(x))), kv
