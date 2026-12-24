"""Prefix-invariant causal LM with additive pre-LN or prefix-safe Attention Residuals."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from .attention import Segments, resolve_backend
from .attnres import AttnResBlock, PrefixAttnRes, mix_sources
from .config_prefix_lm import PrefixLMConfig
from .layers import HierarchicalLayerNorm, PreLNBlock, TriangularLinear
from .readout import cumulative_logits, prefix_loss
from .rotary import rotary_tables

# Transformers renamed the cache argument and model output field in v5.
_CACHE_KEY = "cache" if "cache" in BaseModelOutputWithPast.__dataclass_fields__ else "past_key_values"


@dataclass
class PrefixLMOutput(BaseModelOutputWithPast):
    exit_states: tuple | None = None


@dataclass
class PrefixCausalLMOutput(CausalLMOutputWithPast):
    exit_logits: dict | None = None


class PrefixLMPreTrainedModel(PreTrainedModel):
    config_class = PrefixLMConfig
    base_model_prefix = "model"
    _no_split_modules = ["PreLNBlock", "AttnResBlock"]

    @torch.no_grad()
    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear, TriangularLinear)):
            row_std = self.config.row_init_std if isinstance(module, TriangularLinear) else None
            nn.init.normal_(module.weight, std=row_std or self.config.initializer_range)
            if row_std is not None:
                # Row r contains r tiles. Preserve the random draws and scale the entire fan-in together.
                for r, row in enumerate(module.weight.split(tuple(range(1, module.max_blocks + 1))), 1):
                    row.mul_(module.init_gain * r ** -0.5)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, HierarchicalLayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, PrefixAttnRes):
            nn.init.zeros_(module.query)


def _attention_inputs(ids, position_ids, attention_mask, cu_seqlens, past_length, *, flash_varlen=False):
    """Build shared positions and masks once. FlashAttention reads packed offsets directly."""
    batch, length = ids.shape
    positions = torch.arange(past_length, past_length + length, device=ids.device)
    total = past_length + length
    mask = None
    if cu_seqlens is not None:
        if (batch != 1 or past_length or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2
                or cu_seqlens.dtype not in (torch.int32, torch.int64)):
            raise ValueError("cu_seqlens requires integer offsets for one flattened sequence without history")
        cu_seqlens = cu_seqlens.to(ids.device)
        valid = (cu_seqlens[0] == 0) & (cu_seqlens[-1] == length) & (cu_seqlens[1:] > cu_seqlens[:-1]).all()
        torch._assert_async(valid, "cu_seqlens must partition the input into nonempty sequences")
        if position_ids is None or not flash_varlen:
            segment = torch.bucketize(positions, cu_seqlens[1:], right=True)
            if position_ids is None and attention_mask is None:
                position_ids = positions - cu_seqlens[segment]
        if flash_varlen:
            # An upper bound avoids synchronizing the host to read the longest document.
            return position_ids, Segments(cu_seqlens.to(dtype=torch.int32, device=ids.device).contiguous(), length)
    if attention_mask is not None or cu_seqlens is not None:
        mask = positions[:, None] >= torch.arange(total, device=ids.device)
        if attention_mask is not None:
            if attention_mask.shape != (batch, total):
                raise ValueError("attention_mask must cover the complete history")
            mask = mask & attention_mask[:, None, None, :].bool()
            if position_ids is None:
                counts = attention_mask.long().cumsum(-1)
                if cu_seqlens is not None:
                    # Reset positions at every document, including padded packed inputs.
                    starts = cu_seqlens[segment].long()
                    counts = counts - F.pad(counts, (1, 0))[:, starts]
                position_ids = (counts - 1).clamp_min(0)[:, -length:]
        if cu_seqlens is not None:
            mask = mask & (segment[:, None] == segment)
    if position_ids is None:
        position_ids = positions
    return position_ids, mask


class PrefixLMModel(PrefixLMPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = (nn.Embedding(config.max_position_embeddings, config.hidden_size)
                                    if config.position_embedding_type == "learned_absolute" else None)
        use_attnres = config.residual_mode == "attnres"
        block = AttnResBlock if use_attnres else PreLNBlock
        self.layers = nn.ModuleList(block(config, i) for i in range(config.num_hidden_layers))
        self.norm = HierarchicalLayerNorm(config)
        self.q_out = PrefixAttnRes(config) if use_attnres else None
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    def forward(
        self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=None,
        output_hidden_states=False, return_dict=True, width=None, depth=None, cu_seqlens=None, exit_depths=None,
    ):
        config = self.config
        width = config.num_attention_heads if width is None else width
        depth = config.num_hidden_layers if depth is None else depth
        if not 1 <= width <= config.num_attention_heads or not 1 <= depth <= config.num_hidden_layers:
            raise ValueError("width and depth must be positive and within the model")
        if input_ids.ndim != 2 or not input_ids.size(1):
            raise ValueError("input_ids must have shape [batch, nonempty sequence]")
        use_cache = config.use_cache if use_cache is None else use_cache
        if cu_seqlens is not None and use_cache:
            raise ValueError("Caching segmented inputs is not supported")
        dynamic = isinstance(past_key_values, DynamicCache)
        past_length = 0
        if dynamic:
            past_length = past_key_values.get_seq_length()
            if past_length:
                keys = (past_key_values.layers[0].keys if hasattr(past_key_values, "layers")
                        else past_key_values.key_cache[0])
                if keys.size(1) != width:
                    raise ValueError("Changing cache width requires a new prefill or a progressive decoder")
            if past_length and (past_key_values.get_seq_length(depth - 1) != past_length
                                or past_key_values.get_seq_length(depth) != 0):
                raise ValueError("Changing cache depth requires a new prefill")
        elif past_key_values is not None:
            if len(past_key_values) != depth or past_key_values[0][0].size(1) != width:
                raise ValueError("Changing cache width or depth requires a new prefill or a progressive decoder")
            past_length = past_key_values[0][0].size(2)
        if past_length + input_ids.size(1) > config.max_position_embeddings and cu_seqlens is None:
            raise ValueError("Input exceeds max_position_embeddings")
        flash_varlen = False
        if cu_seqlens is not None and attention_mask is None and not config.fp32_attention:
            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else self.embeddings.weight.dtype
            flash_varlen = resolve_backend(config.attention_backend, input_ids.device, dtype, config.head_dim) == "flash_attn"
        position_ids, mask = _attention_inputs(
            input_ids, position_ids, attention_mask, cu_seqlens, past_length, flash_varlen=flash_varlen,
        )
        h = width * config.width_block_size
        x = F.embedding(input_ids, self.embeddings.weight[:, :h])
        rotary = None
        if self.position_embeddings is None:
            dtype = x.dtype
            if torch.is_autocast_enabled(x.device.type) and not config.fp32_attention:
                dtype = torch.get_autocast_dtype(x.device.type)
            rotary = rotary_tables(position_ids, config.head_dim, config.rope_theta, dtype)
        else:
            x = x + F.embedding(position_ids, self.position_embeddings.weight[:, :h])
        history = [x] if output_hidden_states else None
        state = x if self.q_out is None else (x,)
        cache = [] if use_cache and not dynamic else None
        exits = []
        for i, layer in enumerate(self.layers):
            past = past_key_values if dynamic or past_key_values is None else past_key_values[i]
            state, kv = layer(state, mask, past, use_cache, rotary)
            if cache is not None:
                cache.append(kv)
            final = i + 1 == depth
            readout = final or (exit_depths is not None and i + 1 in exit_depths)
            if readout or output_hidden_states:
                x = state if self.q_out is None else self.q_out(state)
                if readout:
                    exits.append(self.norm(x))
                if output_hidden_states:
                    history.append(exits[-1] if final else x)
            if final:
                break
        output = PrefixLMOutput(
            last_hidden_state=exits[-1],
            **{_CACHE_KEY: (past_key_values if dynamic else tuple(cache)) if use_cache else None},
            hidden_states=tuple(history) if output_hidden_states else None,
            exit_states=tuple(exits) if exit_depths is not None else None,
        )
        return output if return_dict else output.to_tuple()


class PrefixLMForCausalLM(PrefixLMPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embeddings.weight"}
    # Runtime memory budget, local to this model and independent of saved weights.
    fused_ce_tokens = 0

    def __init__(self, config):
        super().__init__(config)
        self.model = PrefixLMModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def forward(
        self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, labels=None, use_cache=None,
        output_hidden_states=False, return_dict=True, width=None, depth=None, cu_seqlens=None,
        return_all_logits=False, logits_to_keep=0, cache_position=None, cache=None,
    ):
        """Select one width/depth, or train all configured exits from one backbone pass."""
        c = self.config
        joint = labels is not None or return_all_logits
        widths = c.exit_widths if joint and width is None else [c.num_attention_heads if width is None else width]
        depths = c.exit_depths if joint and depth is None else [c.num_hidden_layers if depth is None else depth]
        outputs = self.model(
            input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=cache if cache is not None else past_key_values,
            use_cache=use_cache, output_hidden_states=output_hidden_states, width=widths[-1], depth=depths[-1],
            cu_seqlens=cu_seqlens, exit_depths=depths,
        )
        weight = self.lm_head.weight
        loss = logits = exit_logits = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("Pass unshifted labels with the same shape as input_ids")
            targets = labels[:, 1:]
            if attention_mask is not None:
                live = attention_mask[:, -input_ids.size(1):].bool()
                targets = targets.masked_fill(~(live[:, :-1] & live[:, 1:]), -100)
            if cu_seqlens is not None:
                starts = cu_seqlens[1:-1].to(device=targets.device, dtype=torch.long)
                targets = targets.index_fill(1, starts - 1, -100)
            loss = prefix_loss(
                outputs.exit_states, weight, targets, widths, depths, c.loss_type, c.loss_chunk_tokens, c.fuse_prefix_loss,
                c.classifier_backend, fused_ce_tokens=self.fused_ce_tokens,
            )
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        if return_all_logits:
            exit_logits = {}
            for d, state in zip(depths, outputs.exit_states):
                for k, z in cumulative_logits(state[:, keep], weight, widths).items():
                    exit_logits[k, d] = z
            logits = exit_logits[widths[-1], depths[-1]]
        elif labels is None or not self.training:
            hidden = outputs.last_hidden_state[:, keep]
            logits = F.linear(hidden, weight[:, :hidden.size(-1)])
        output = PrefixCausalLMOutput(
            loss=loss, logits=logits, **{_CACHE_KEY: getattr(outputs, _CACHE_KEY)},
            hidden_states=outputs.hidden_states, exit_logits=exit_logits,
        )
        return output if return_dict else output.to_tuple()

    def configure_depth_optimizer(self, optimizer):
        """Apply CompleteP's residual-block Adam epsilon once, before creating the scheduler."""
        scale = self.config.residual_scale
        if scale == 1.0:
            return
        hidden = set(self.model.layers.parameters())
        for group in list(optimizer.param_groups):
            blocks = [p for p in group["params"] if p in hidden]
            if not blocks:
                continue
            eps = group["eps"] * scale
            if len(blocks) == len(group["params"]):
                group["eps"] = eps
            else:
                group["params"] = [p for p in group["params"] if p not in hidden]
                optimizer.add_param_group({**group, "params": blocks, "eps": eps})

    @torch.no_grad()
    def normalize_gradients_(self):
        """Apply Eq. 7 once after accumulation and distributed reduction, before clipping."""
        c = self.config
        if not c.membership_normalized_gradients:
            return
        k = c.num_attention_heads
        widths = c.exit_widths
        factors = [len(widths) / max(1, sum(w >= r for w in widths)) for r in range(1, k + 1)]
        scale = self.model.norm.weight.new_tensor(factors)
        packed = scale.repeat_interleave(torch.arange(1, k + 1, device=scale.device), output_size=k * (k + 1) // 2)
        for module in self.modules():
            if isinstance(module, TriangularLinear):
                if module.weight.grad is not None:
                    module.weight.grad.mul_(packed[:, None])
                if module.bias is not None and module.bias.grad is not None:
                    module.bias.grad.mul_(scale[:, None])
            elif isinstance(module, (nn.Embedding, nn.Linear)):
                if module is self.lm_head and module.weight is self.model.embeddings.weight:
                    continue
                if module.weight.grad is not None:
                    module.weight.grad.view(-1, k, c.width_block_size).mul_(scale[:, None])
            elif isinstance(module, (HierarchicalLayerNorm, PrefixAttnRes)):
                for param in module.parameters():
                    if param.grad is not None:
                        param.grad.view(k, -1).mul_(scale[:, None])

    def compile_blocks(self):
        """Compile stable shapes in place, preserving tied weights and checkpoint names."""
        if self.model.q_out is None:
            for block in self.model.layers:
                block.compile(fullgraph=True)
            return

        # Keep the variable-length source tuple outside Dynamo. The reference
        # fallback shares one compiled mixer. Triton reads the tuple directly.
        mixer = torch.compile(mix_sources, dynamic=True, fullgraph=True)
        for reader in self.model.modules():
            if isinstance(reader, PrefixAttnRes):
                reader.mix = mixer
        for block in self.model.layers:
            block.attention_stage = torch.compile(block.attention_stage, fullgraph=True)
            block.mlp_stage = torch.compile(block.mlp_stage, fullgraph=True)

    def progressive_decoder(self, depth=None):
        from .progressive import ProgressiveDecoder

        return ProgressiveDecoder(self, depth)
