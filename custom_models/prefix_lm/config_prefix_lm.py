"""GPT-2 settings for the width-invariant transformer."""
import math

from transformers import PretrainedConfig


class PrefixLMConfig(PretrainedConfig):
    model_type = "prefix_lm"
    keys_to_ignore_at_inference = ["cache", "past_key_values", "exit_logits"]
    # Leave the default out of existing serialized training states.
    fp32_attention = False

    def __init__(
        self,
        vocab_size=50257,
        hidden_size=768,
        intermediate_size=None,
        num_hidden_layers=12,
        num_attention_heads=12,
        max_position_embeddings=1024,
        norm_eps=1e-5,
        initializer_range=0.02,
        projection_bias=True,
        exit_widths=None,
        exit_depths=None,
        residual_mode="add",
        attnres_group_sublayers=1,
        attnres_eps=1e-6,
        loss_type="hsd",
        membership_normalized_gradients=True,
        loss_chunk_tokens=128,
        fuse_prefix_loss=True,
        fuse_triangular_linear=True,
        use_cache=False,
        tie_word_embeddings=True,
        bos_token_id=50256,
        eos_token_id=50256,
        classifier_backend="auto",
        fuse_attnres=True,
        fuse_hierarchical_norm=True,
        triangular_backend="packed",
        completep_base_depth=None,
        fp32_attention=False,
        attention_backend="auto",
        row_init_std=None,
        position_embedding_type="learned_absolute",
        rope_theta=10000.0,
        init_reference_depth=None,
        mu_elastic_hidden=False,
        **kwargs,
    ):
        super().__init__(tie_word_embeddings=tie_word_embeddings, bos_token_id=bos_token_id,
                         eos_token_id=eos_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = 4 * hidden_size if intermediate_size is None else intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.norm_eps = norm_eps
        self.initializer_range = initializer_range
        if row_init_std is not None and (not math.isfinite(row_init_std) or row_init_std <= 0):
            raise ValueError("row_init_std must be positive and finite")
        self.row_init_std = row_init_std
        if position_embedding_type not in ("learned_absolute", "rope"):
            raise ValueError("position_embedding_type must be learned_absolute or rope")
        if not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ValueError("rope_theta must be positive and finite")
        self.position_embedding_type = position_embedding_type
        self.rope_theta = rope_theta
        if init_reference_depth is not None:
            if type(init_reference_depth) is not int or init_reference_depth < 1 or row_init_std is None:
                raise ValueError("init_reference_depth requires a positive depth and row_init_std")
            if completep_base_depth is not None:
                raise ValueError("E0 initialization and CompleteP are separate recipes")
        self.init_reference_depth = init_reference_depth
        if not isinstance(mu_elastic_hidden, bool) or (mu_elastic_hidden and row_init_std is None):
            raise ValueError("mu_elastic_hidden must be a boolean and requires row_init_std when enabled")
        self.mu_elastic_hidden = mu_elastic_hidden
        self.projection_bias = projection_bias
        self.residual_mode = residual_mode
        self.completep_base_depth = completep_base_depth
        self.attnres_group_sublayers = attnres_group_sublayers
        self.attnres_eps = attnres_eps
        self.loss_type = loss_type
        self.membership_normalized_gradients = membership_normalized_gradients
        self.loss_chunk_tokens = loss_chunk_tokens
        self.fuse_prefix_loss = fuse_prefix_loss
        self.fuse_triangular_linear = fuse_triangular_linear
        self.classifier_backend = classifier_backend
        self.fuse_attnres = fuse_attnres
        self.fuse_hierarchical_norm = fuse_hierarchical_norm
        self.triangular_backend = triangular_backend
        self.use_cache = use_cache
        if min(vocab_size, hidden_size, self.intermediate_size, num_attention_heads, num_hidden_layers,
               max_position_embeddings, norm_eps, attnres_eps, loss_chunk_tokens) <= 0:
            raise ValueError("Dimensions, chunk size and epsilons must be positive")
        if position_embedding_type == "rope" and (hidden_size // num_attention_heads) % 2:
            raise ValueError("RoPE requires an even head dimension")
        if hidden_size % num_attention_heads or self.intermediate_size % num_attention_heads:
            raise ValueError("Hidden and intermediate sizes must be divisible by the head count")
        if residual_mode not in ("add", "attnres"):
            raise ValueError("residual_mode must be add or attnres")
        if not isinstance(fp32_attention, bool) or (fp32_attention and residual_mode != "add"):
            raise ValueError("fp32_attention is a boolean precision control for additive pre-LN")
        if fp32_attention:
            self.fp32_attention = True
        if attention_backend not in ("auto", "flash_attn", "sdpa"):
            raise ValueError("attention_backend must be auto, flash_attn or sdpa")
        if fp32_attention and attention_backend == "flash_attn":
            raise ValueError("FlashAttention does not support fp32_attention")
        self.attention_backend = attention_backend
        if completep_base_depth is not None:
            if type(completep_base_depth) is not int or completep_base_depth < 1:
                raise ValueError("completep_base_depth must be a positive integer")
            if residual_mode != "add":
                raise ValueError("CompleteP depth scaling requires additive pre-LN")
        if residual_mode == "attnres" and (not isinstance(attnres_group_sublayers, int) or attnres_group_sublayers < 1):
            raise ValueError("Attention residuals need a positive group size in sublayers")
        if loss_type not in ("hsd", "cross_entropy"):
            raise ValueError("loss_type must be hsd or cross_entropy")
        if classifier_backend not in ("auto", "bmm", "parallel"):
            raise ValueError("classifier_backend must be auto, bmm or parallel")
        if triangular_backend not in ("packed", "cublas"):
            raise ValueError("triangular_backend must be packed or cublas")
        self.exit_widths = list(range(1, num_attention_heads + 1) if exit_widths is None else exit_widths)
        self.exit_depths = [num_hidden_layers] if exit_depths is None else list(exit_depths)
        for name, values, maximum in (("exit_widths", self.exit_widths, num_attention_heads),
                                      ("exit_depths", self.exit_depths, num_hidden_layers)):
            if not values or values != sorted(set(values)) or any(type(i) is not int or not 1 <= i <= maximum for i in values):
                raise ValueError(f"{name} must be strictly increasing integers in [1, {maximum}]")

        # These are derived properties of this implementation. Reject inconsistent
        # serialized configs instead of silently changing the block partition.
        block = hidden_size // num_attention_heads
        fixed = dict(
            head_dim=block, width_block_size=block, ffn_block_size=self.intermediate_size // num_attention_heads,
            num_key_value_heads=num_attention_heads, hidden_act="gelu_new",
            projection_layout="block_lower_triangular", norm_type="hierarchical_layernorm",
            hidden_dropout=0.0, attention_dropout=0.0, lm_head_bias=False,
            attnres_query_block_size=block, attnres_query_init="zeros", attnres_scoring="prefix_rms",
            attnres_shared_exit_query=True, width_weighting="uniform", depth_weighting="proportional_to_depth",
            fuse_norm=False, fuse_cross_entropy=False, fuse_linear_cross_entropy=False,
        )
        for name, value in fixed.items():
            if name in kwargs and kwargs[name] != value:
                raise ValueError(f"{name} must be {value!r} for this Prefix-LM configuration")
            setattr(self, name, value)

    @property
    def output_init_scale(self):
        """Scale only residual output weights at initialization, never the residual sum."""
        if self.init_reference_depth is None:
            return 1.0
        return math.sqrt(self.init_reference_depth / self.num_hidden_layers)

    @property
    def residual_scale(self):
        """CompleteP at fixed width. All exits share the physical model's scale."""
        return 1.0 if self.completep_base_depth is None else self.completep_base_depth / self.num_hidden_layers

    def training_flops_per_token(self, seq_len):
        """Three times the shared forward FLOPs, consistent with the study tables."""
        k, d = self.exit_widths[-1], self.exit_depths[-1]
        b = self.width_block_size
        h = k * b
        tiles = k * (k + 1) // 2
        projections = 2 * d * tiles * b * (4 * b + 2 * self.ffn_block_size)
        causal_attention = 2 * d * seq_len * h
        heads = 2 * h * self.vocab_size * len(self.exit_depths)
        reads = 0
        if self.residual_mode == "attnres":
            g = self.attnres_group_sublayers
            after = [*range(1, 2 * d), *(2 * e for e in self.exit_depths)]
            reads = 4 * h * sum(1 + (m + g - 1) // g for m in after)
        return 3 * (projections + causal_attention + heads + reads)
