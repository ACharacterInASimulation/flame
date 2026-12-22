"""Optional prefix-invariant Attention Residuals, separate from the paper baseline."""
from importlib.util import find_spec

import torch
from torch import nn

from .layers import PreLNBlock, accumulation_dtype


def mix_sources(values, query, eps):
    """Softmax over the source dimension, with separate scores for each width prefix."""
    u = values.to(accumulation_dtype(values))
    dot = (u * query).sum(-1).cumsum(-1)
    n = torch.arange(1, query.size(0) + 1, device=u.device, dtype=u.dtype) * query.size(1)
    scale = torch.rsqrt(u.square().sum(-1).cumsum(-1) / n + eps)
    weights = (dot * scale).softmax(0)
    return (u * weights.unsqueeze(-1)).sum(0).flatten(-2).to(values.dtype)


class PrefixAttnRes(nn.Module):
    """One query row per head. The softmax runs over depth independently for each prefix."""

    def __init__(self, config):
        super().__init__()
        self.block = config.width_block_size
        self.eps = config.attnres_eps
        self.fuse = config.fuse_attnres and self.block == 64 and find_spec("triton") is not None
        self.mix = mix_sources
        self.query = nn.Parameter(torch.zeros(config.num_attention_heads, self.block))

    def forward(self, sources, *, carry=False):
        if self.fuse and self._can_fuse(sources):
            from .fused_attnres import mix

            k = sources[0].size(-1) // self.block
            result = mix(self.query[:k], sources, self.eps, carry)
            return (result[0], result[1:]) if carry else result
        values = torch.stack(sources).unflatten(-1, (-1, self.block))
        result = self.mix(values, self.query[:values.size(-2)], self.eps)
        return (result, sources) if carry else result

    def _can_fuse(self, sources):
        x = sources[0]
        if not x.is_cuda or not 2 <= len(sources) <= 32 or not 0 < x.numel() * 32 < 2**31:
            return False
        if (x.size(-1) % self.block or x.size(-1) > min(16 * self.block, self.query.numel())
                or self.query.device != x.device or not self.query.is_contiguous()):
            return False
        dtype = sources[1].dtype
        if dtype not in (torch.float32, torch.float16, torch.bfloat16) or x.dtype not in (torch.float32, dtype):
            return False
        return all(v.shape == x.shape and v.is_contiguous() and v.storage_offset() % 16 == 0
                   and v.device == x.device and (i == 0 or v.dtype == dtype) for i, v in enumerate(sources))


class AttnResBlock(PreLNBlock):
    """Replace residual sums with immutable raw branches or sums of consecutive branches."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.attn_read = PrefixAttnRes(config) if layer_idx else None
        self.mlp_read = PrefixAttnRes(config)
        group = config.attnres_group_sublayers
        self.new_attn_group = 2 * layer_idx % group == 0
        self.new_mlp_group = (2 * layer_idx + 1) % group == 0

    @staticmethod
    def append(sources, update, new_group):
        if new_group:
            return (*sources, update)
        return (*sources[:-1], sources[-1] + update)

    def attention_stage(self, x, mask, past, use_cache, rotary=None):
        return self.attn(self.attn_norm(x), mask, past, use_cache, rotary)

    def mlp_stage(self, x):
        return self.mlp(self.mlp_norm(x))

    def forward(self, sources, mask=None, past=None, use_cache=False, rotary=None):
        x = sources[0]
        if self.attn_read is not None:
            x, sources = self.attn_read(sources, carry=True)
        update, kv = self.attention_stage(x, mask, past, use_cache, rotary)
        sources = self.append(sources, update, self.new_attn_group)
        x, sources = self.mlp_read(sources, carry=True)
        update = self.mlp_stage(x)
        return self.append(sources, update, self.new_mlp_group), kv
