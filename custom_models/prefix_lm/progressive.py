"""Exact widening for additive pre-LN, including skipped historical heads (paper §§3.3–4)."""
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from .attention import cached_attention
from .layers import accumulation_dtype, norm_origin
from .rotary import rotary_tables, rotate_qk


class ProgressiveDecoder:
    """State for one unpadded batch with a common stopping decision per step.

    A block owns a contiguous prefix of the timeline. If a token needs a wider
    block, first fill any gap in that block using the narrower cached activations.
    Each (block, layer, token) is computed at most once. This exact policy trades
    additional activation storage for the ability to backfill without replay.
    """

    def __init__(self, model, depth=None):
        c = model.config
        if model.training or c.residual_mode != "add":
            raise ValueError("Progressive decoding requires an additive pre-LN model in eval mode")
        self.depth = c.num_hidden_layers if depth is None else depth
        if not 1 <= self.depth <= c.num_hidden_layers:
            raise ValueError("Invalid depth")
        self.model = model
        self.limit = c.max_position_embeddings
        self.block = c.width_block_size
        self.lengths = [0] * c.num_attention_heads
        self.buffers = [{} for _ in self.lengths]
        self.tokens = None
        self.width = 0
        self.logits = None

    @torch.inference_mode()
    def append(self, input_ids, width=1):
        """Append a prompt or continuation and return last-token logits [batch, vocab]."""
        if input_ids.ndim != 2 or not input_ids.size(1):
            raise ValueError("Expected [batch, nonempty sequence]")
        if not 1 <= width <= len(self.lengths):
            raise ValueError("Invalid width")
        tokens = input_ids.clone() if self.tokens is None else torch.cat((self.tokens, input_ids), dim=1)
        if tokens.size(1) > self.limit:
            raise ValueError("Input exceeds max_position_embeddings")
        self.tokens = tokens
        self.logits = None
        self.width = 0
        return self.widen(width)

    @torch.inference_mode()
    def widen(self, width):
        """Extend the current token, keeping its previously computed logits and KV heads."""
        if self.tokens is None or not self.width <= width <= len(self.lengths):
            raise ValueError("Append tokens first and only increase width within a token")
        while self.width < width:
            increment = self._next_block()
            self.logits = increment if self.logits is None else self.logits + increment
            self.width += 1
        return self.logits

    def cascade(self, input_ids, accept):
        """Algorithm 1. The caller supplies accept(logits) and can inspect self.width."""
        logits = self.append(input_ids)
        while self.width < len(self.lengths) and not accept(logits):
            logits = self.widen(self.width + 1)
        return logits.softmax(-1)

    def _next_block(self):
        r = self.width
        start, end = self.lengths[r], self.tokens.size(1)
        cols = slice(r * self.block, (r + 1) * self.block)
        cache = self.buffers[r]

        def write(key, value):
            if key not in cache:
                cache[key] = value.new_empty(value.size(0), self.limit, value.size(2))
            cache[key][:, start:end] = value
            return cache[key][:, :end]

        def prefix(key, value):
            write(key, value)
            if not r:
                return value
            return torch.cat([buf[key][:, start:end] for buf in self.buffers[:r + 1]], dim=-1)

        def norm(key, value, layer):
            u = value.to(accumulation_dtype(value))
            if r:
                previous = self.buffers[r - 1][key][:, start:end]
                origin = previous[..., 2:]
            else:
                origin = norm_origin(u)
            u = u - origin
            sums = torch.stack((u.sum(-1), u.square().sum(-1)), dim=-1)
            if r:
                sums = sums + previous[..., :2]
            write(key, torch.cat((sums, origin), dim=-1))
            mean, second = (sums / cols.stop).split(1, dim=-1)
            y = (u - mean) * torch.rsqrt((second - mean.square()).clamp_min(0) + layer.eps)
            return (y * layer.weight[cols] + layer.bias[cols]).to(value.dtype)

        backbone = self.model.model
        positions = torch.arange(start, end, device=self.tokens.device)
        x = F.embedding(self.tokens[:, start:end], backbone.embeddings.weight[:, cols])
        rotary = None
        if backbone.position_embeddings is None:
            dtype = x.dtype
            if torch.is_autocast_enabled(x.device.type) and not backbone.config.fp32_attention:
                dtype = torch.get_autocast_dtype(x.device.type)
            rotary = rotary_tables(positions, self.block, backbone.config.rope_theta, dtype)
        else:
            x = x + F.embedding(positions, backbone.position_embeddings.weight[:, cols])
        for i in range(self.depth):
            layer = backbone.layers[i]
            with torch.autocast(x.device.type, enabled=False) if layer.fp32_attention else nullcontext():
                attention_input = x.to(accumulation_dtype(x)) if layer.fp32_attention else x
                u = norm((i, "attn_stats"), attention_input, layer.attn_norm)
                qkv = layer.attn.qkv.row(prefix((i, "attn_in"), u), r).unflatten(-1, (3, 1, self.block))
                q, k, v = rotate_qk(qkv, rotary).squeeze(3).unbind(2)
                k = write((i, "key"), k)
                v = write((i, "value"), v)
                head = cached_attention(q.unsqueeze(2), k.unsqueeze(2), v.unsqueeze(2), layer.attn.backend).squeeze(2)
                x = layer.add_residual(x, layer.attn.out.row(prefix((i, "head"), head), r)).to(x.dtype)
            u = norm((i, "mlp_stats"), x, layer.mlp_norm)
            up = layer.mlp.up.row(prefix((i, "mlp_in"), u), r)
            update = layer.mlp.down.row(prefix((i, "inner"), F.gelu(up, approximate="tanh")), r)
            x = layer.add_residual(x, update)
        self.lengths[r] = end
        u = norm("final_stats", x, backbone.norm)
        logits = F.linear(u[:, -1], self.model.lm_head.weight[:, cols])
        return logits.to(accumulation_dtype(logits))
