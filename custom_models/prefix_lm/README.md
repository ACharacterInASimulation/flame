# Prefix-LM in Flame

See the [width-64 E0 recipe and audit](../../experiments/prefix_lm/width_tuning/E0.md) for the independent RoPE models. The examples below retain the earlier settings.

[Paper](https://arxiv.org/pdf/2611.41819v1) · [Project](../../experiments/prefix_lm/README.md) · [Cost tables](../../experiments/prefix_lm/tables/README.md) · [Tests](../../tests/test_prefix_lm.py)

For a fixed token history, mask, positions and weights, width `k` through layer `d` reproduces the first `64k` channels and first `k` KV heads of a full pass at that layer, up to floating-point error. The prefix is along the **hidden dimension**. Token attention stays causal.

## Train only the widest exit

Choose [additive pre-LN](../../configs/prefix_lm/gpt2_small_widest_preln.json) or [Full AttnRes](../../configs/prefix_lm/gpt2_small_widest_attnres.json) to train width 12 at layer 12 with one ordinary next-token cross-entropy. Both keep 64 channels per block and all 12 heads. There is no distillation, exit sampling or membership gradient scaling. Full AttnRes keeps all 24 raw branch outputs. Narrow predictions remain prefix-invariant, but this training objective provides no direct supervision for their logits.

Run a short check using the existing Flame job as the optimizer and data template. Set `mode=preln` for the additive variant. Give each run a fresh output directory.

```bash
mode=attnres
torchrun --standalone --nproc-per-node=1 -m flame.train \
  --job.config_file configs/prefix_lm/preln.toml \
  --model.config "configs/prefix_lm/gpt2_small_widest_${mode}.json" \
  --job.dump_folder "exp/prefix_lm/widest/${mode}/smoke" \
  --training.data_parallel_replicate_degree 1 \
  --training.gradient_accumulation_steps 1 --training.steps 10 \
  --lr_scheduler.warmup_steps 1 --metrics.log_freq 1
```

For the [matched dense GPT comparison](../../experiments/prefix_lm/README.md#widest-exit-against-dense-gpt), use `python -m experiments.prefix_lm.benchmark_widest --reference`. The separate 12-width and 48-exit jobs below retain their original objectives.

## Start with additive pre-LN

[The baseline model](../../configs/prefix_lm/gpt2_small_preln.json) follows the paper's width construction, objective and gradient normalization in §§3.1–3.2. It uses the project's GPT-2 small dimensions, learned positions, tied embeddings and zero dropout. [The job](../../configs/prefix_lm/preln.toml) is a project training recipe. Its learning rate, batch schedule and data split are experimental choices. Training starts from scratch.

From the repository root with Flame's dependencies installed, launch the 20B-token job on four GPUs with the following command.

```bash
torchrun --standalone --nproc-per-node=4 -m flame.train \
  --job.config_file configs/prefix_lm/preln.toml
```

For an offline smoke test with an existing GPT-2 packed binary dataset and a local tokenizer, override the paths and number of steps. Use a fresh dump directory for a fresh run.

```bash
torchrun --standalone --nproc-per-node=1 -m flame.train \
  --job.config_file configs/prefix_lm/preln.toml \
  --job.dump_folder exp/prefix_lm/smoke \
  --model.tokenizer_path /path/to/gpt2-tokenizer \
  --training.dataset packed_bin --training.data_dir /path/to/packed-data \
  --training.dataset_split train --training.num_workers 0 \
  --training.data_parallel_replicate_degree 1 \
  --training.gradient_accumulation_steps 1 --training.steps 3 \
  --lr_scheduler.warmup_steps 1 --metrics.log_freq 1
```

This model supports one GPU or replicated data parallelism with shard degree 1. Keep tensor, pipeline and context parallel degrees at 1. Both job files enable `training.compile`. Pre-LN compiles each complete block. AttnRes compiles attention and MLP with their respective norms. The growing source tuple stays outside the compiled graph. Triton reads each source directly. The PyTorch fallback stacks the tuple and shares a dynamic mixer across readers. Set `compile = false` in the TOML for eager execution. Allow for compilation time on the first step.

| Comparison | `residual_mode` | `attnres_group_sublayers` |
|---|---|---|
| Paper baseline | `"add"` | ignored |
| Full Attention Residuals | `"attnres"` | `1` |
| Block Attention Residuals | `"attnres"` | `6` |

For a controlled comparison, copy the baseline JSON, change just these fields and pass the copy via `--model.config` with a distinct `--job.dump_folder`. The [joint study JSON](../../configs/prefix_lm/gpt2_small.json) also changes the supervised depths, loss and gradient normalization. [Its job](../../configs/prefix_lm/train.toml) uses eight replicas.

[The model](modeling_prefix_lm.py) selects the block class at construction. [PreLNBlock](layers.py) executes the two ordinary residual additions directly. It has no queries, history buffers or depth softmax. [AttnResBlock](attnres.py) shares its projections and norms and adds learned depth mixing. Its extra memory and compute depend on the group size.

## CompleteP across depth

Set `"completep_base_depth": 3` in an additive model JSON to transfer a three-layer setting to other **physical** depths at fixed width. Omit the field to retain the original Prefix-LM parameterization. Leave it unset for AttnRes, whose learned mixing already changes the residual path.

This implements the depth terms of [CompleteP, Table 1](https://arxiv.org/pdf/2505.01618#page=4) with α = 1 and width multiplier 1. Each pre-LN attention and MLP update uses `x + (3 / num_hidden_layers) * branch`. The multiplier is constant across all early exits of a given model, including cached and progressive inference. For example, a three-layer exit in a twelve-layer network still uses 0.25. An independent three-layer model uses 1.

Flame applies the same factor to AdamW epsilon for all parameters inside the transformer blocks, including the block norms and biases. The embedding, tied head, position table and final norm keep base epsilon. Peak LR, initialization, weight decay, attention temperature and LayerNorm epsilon stay fixed with depth. We retain Flame's decay policy and Prefix-LM's tied head and hierarchical norms. This adaptation makes no assumption of transfer across different widths or training durations.

With a standalone AdamW optimizer, call `model.configure_depth_optimizer(optimizer)` once before creating the LR scheduler. Use separate output paths for scaled and unscaled runs. Read the [tuning results and reproduction steps](../../experiments/prefix_lm/DEPTH_TUNING.md) before choosing a peak LR.

## Inference

```python
import torch
from transformers import AutoConfig, AutoModelForCausalLM
import custom_models  # register prefix_lm

config = AutoConfig.from_pretrained("configs/prefix_lm/gpt2_small_preln.json")
model = AutoModelForCausalLM.from_config(config).eval()  # random weights
ids = torch.tensor([[4, 12, 7]])
with torch.inference_mode():
    fixed = model(ids, width=3, depth=12, logits_to_keep=1, use_cache=True)
    exits = model(ids, return_all_logits=True, logits_to_keep=1).exit_logits
    torch.testing.assert_close(fixed.logits, exits[3, 12], atol=1e-5, rtol=1e-4)
    decoder = model.progressive_decoder()
    narrow = decoder.append(ids, width=1)
    wider = decoder.widen(3)
    torch.testing.assert_close(wider, fixed.logits[:, -1], atol=1e-5, rtol=1e-4)
```

- Fixed exits accept one-based `width` and `depth`. With neither argument, inference selects maximum width and depth. The ordinary KV cache has one pair of tensors of shape `[batch, k, history, 64]` per active layer. Keep the same exit during cached generation. Hugging Face generation supports `model.generate(ids, width=3, depth=12, use_cache=True, max_new_tokens=8)`.
- [Progressive decoding](progressive.py) implements exact backfilling and Algorithm 1 for additive pre-LN. It accepts an unpadded batch at fixed depth. Each `append` may start at a new width. `widen` adds only missing blocks and their logit increments. For skipped past heads, it computes their missing token suffix using cached narrower activations. This exact policy stores additional intermediate features beyond the KV bytes in the tables. `decoder.cascade(ids, accept)` calls a user-supplied stopping rule on the batch's last-token logits and returns probabilities. The implementation has no trained router.
- With `return_all_logits=True`, the result holds all requested vocabulary tensors. Limit this to short inputs or set `logits_to_keep=1` for final-token comparisons. Exit keys are `(width, depth)`.

## Attention implementation

The default `attention_backend="auto"` uses the same external [FlashAttention 2](https://github.com/Dao-AILab/flash-attention#how-to-use-flashattention) package as [FLA's attention layer](https://github.com/fla-org/flash-linear-attention/blob/42c22207f6767e7cf5e46e89be70fd0d9040776d/fla/layers/attn.py). Install `flash-attn>=2.7.4,<3` against the active CUDA and PyTorch build. The optional project extra is `flash`. The [dispatcher](attention.py) is shared by pre-LN, attention residuals and the dense benchmark.

| Input | Execution |
|---|---|
| SM80+ CUDA, BF16/FP16, up to 256 channels per head | One packed QKV call across active heads |
| Flat `cu_seqlens` without padding or history | Packed variable-length FlashAttention with reset positions and no quadratic mask |
| Cached or progressive decoding | Separate Q, K and V with causal alignment at the end of the cache |
| Explicit padding mask | PyTorch SDPA to preserve the existing mask semantics |
| CPU, FP32 attention, missing extension or unsupported hardware in auto mode | PyTorch SDPA |

Use `--attention-backend flash_attn` on the [individual trainer](../../experiments/prefix_lm/tune_depth.py) to require the external kernel for its unmasked BF16 batches. Use `--attention-backend sdpa` to reproduce the previous backend. The trainer records the resolved choice and preserves it when resuming. The FlashAttention backward honors PyTorch's deterministic setting. See the [A100 checks](../../experiments/prefix_lm/FLASH_ATTENTION.md) for performance and numerical limits.

## Training objective

[The readout](readout.py) forms cumulative logits from disjoint blocks of the tied embedding, once per supervised depth. Pass **unshifted** labels. The model shifts once, ignores `-100`, masks padding when `attention_mask` is supplied, and skips document boundaries when a flat `cu_seqlens` is supplied. Offsets must start at zero, increase strictly and end at the token count. The SDPA fallback constructs an explicit block-diagonal mask for segmented inputs.

- `loss_type="hsd"` implements Eq. 6. The widest exit uses hard-label cross-entropy. Each smaller exit uses the next wider exit as a detached KL teacher. Average these terms uniformly at each depth. For perplexity, measure one exit’s next-token cross-entropy by specifying one width and depth with labels.
- `loss_type="cross_entropy"` gives every exit hard labels. Both objectives weight supervised depths by `d / sum(exit_depths)`. The paper baseline uses depth 12 only.
- With `membership_normalized_gradients=true`, Flame applies Eq. 7 once after gradient accumulation and reduction, before clipping. For a standalone loop training the configured exits, call `model.normalize_gradients_()` at the same point. The tied matrix is scaled once.
- Training with labels returns `output.loss`. For multiple exits, the loss tiles tokens, computes the true scalar and saves first derivatives for backward. The gradient of each HSD increment telescopes to `(p_r - one_hot(y)) / K` before token and depth weights. Higher-order differentiation is unsupported.
- A single exit uses one tied linear projection. On CUDA the fast path rounds the temporary vocabulary dimension up to a multiple of 64, masks the extra logits to negative infinity, ignores the final position of each sequence and calls FLA's in-place fused cross-entropy. Checkpoints retain exactly 50,257 GPT-2 rows. Above 2²⁸ logit elements the classifier returns to bounded token tiles. `fuse_prefix_loss=false` disables the FLA kernel.

### Membership normalization and AdamW

With a **single supervised width** every active block belongs to that width. Its multiplier is exactly one. With all `K` widths supervised, block `r` contributes to `K − r + 1` widths. [Prefix-LM §3.2, Eq. 7](https://arxiv.org/pdf/2611.41819#page=6) rescales its accumulated gradient by `a = K / (K − r + 1)`. For 12 widths, the first block gets 1 and the last gets 12.

For a fixed positive factor `a` applied from the start to a given coordinate, [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) scales the first moment by `a` and the second by `a²`. Given the same raw gradients and no clipping, its adaptive term becomes

$$
\frac{a\hat m_t}{\sqrt{a^2\hat v_t}+\epsilon}
=\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon/a}.
$$

The factor cancels exactly at zero epsilon for nonzero second moments, and approximately when the gradient RMS is large relative to epsilon. Decoupled weight decay stays unchanged. [Flame](../../flame/train.py) applies membership normalization **before global norm clipping**. If normalization changes the clipping coefficient differently from step to step, even the early blocks can receive different updates.

Keep `membership_normalized_gradients=false` for the matched CE experiments and `true` for the HSD paper baseline. The [gradient replay](../../experiments/prefix_lm/WIDTH_TRANSFER.md#does-membership-normalization-affect-adamw) measures the difference on real packed batches.

### Classifier for 48 exits

The [joint config](../../configs/prefix_lm/gpt2_small.json) uses `classifier_backend="auto"` and `loss_chunk_tokens=1024`. The [streaming Triton classifier](fused_classifier.py) handles the 12 widths at each of four depths. It works with both additive pre-LN and AttnRes. The tied weight, loss weighting and model checkpoint layout stay the same.

1. Each program projects a tile of tokens against 64 vocabulary rows. It rounds each 64-channel dot product to BF16 as in the original batched matrix multiply (BMM), accumulates prefix logits in FP32, and writes one FP32 log-sum-exp per token, width and vocabulary tile. The per-width vocabulary contributions stay in registers.
2. A second reduction combines the tiles, excluding the partial tile's invalid columns. The target contribution of block `r` occurs in `K-r+1` exits for one-based `r`. Computing that contribution directly avoids gathering it from a large logit tensor.
3. For gradients, recompute the widest logits in registers and subtract one block at a time. The derivative for block `r` sums `softmax(z_i) - one_hot(y)` over widths `i ≥ r`, with the same token and depth weights as the loss. Batched GEMMs consume this derivative for both hidden and weight gradients before advancing to the next vocabulary slice.

At 1,024 targets, 12 widths and 50,257 vocabulary entries, a full BF16 contribution tensor at one depth would take 1.15 GiB. The new forward statistics use about 37 MiB. The gradient buffer holds at most 8,192 vocabulary entries at once (192 MiB). These buffers are used at different times. The [benchmarks](../../experiments/prefix_lm/README.md#48-exit-classifier) include other allocations such as parameter gradients.

| Setting | Behavior |
|---|---|
| `classifier_backend="auto"` | Stream consecutive widths starting at 1 for CUDA BF16 label-only CE with Triton, 2–16 blocks of 64 channels and vocabulary size 4,096–262,144. The streaming path caps token chunks at 4,096. |
| `classifier_backend="parallel"` | For an even number of eligible widths, project pairs of blocks together, scan them with `tl.cumsum`, then carry the final prefix into the next pair. Odd counts use the ordinary streaming scan. |
| `classifier_backend="bmm"` | Use the previous tiled BMM and [fused loss](fused_readout.py). This also handles HSD automatically. The width-only job retains its 512-token chunks. |
| `fuse_prefix_loss=false` | Force the PyTorch reference. CPU and sparse width lists also use PyTorch. Consider `loss_chunk_tokens=128` or smaller for this path. |

Requesting `return_all_logits=True` still constructs the requested vocabulary tensors explicitly. Leave it disabled during training.

## Width and depth

Let `r` be a one-based width block, `k` the number active and `d` the number of complete transformer layers. Each layer contains **two sublayers**, attention and MLP. A width block adds one Q/K/V head of dimension 64, 64 residual channels and 256 intermediate channels. Thus `H = 64k` and `F = 256k`. Keep all block boundaries even for a static model or a depth-only run.

| Component | Rule for block r |
|---|---|
| Token and learned position embeddings | Look up a common embedding, then take its first `H` channels. Use the same positions across all widths. |
| Hidden projections | Output row block `r` reads input blocks `1…r`. Apply separately to Q, K, V, O, FFN up and FFN down. Add only the corresponding bias. |
| Pre-LN and final LN | Compute FP32 mean and population variance over the first `64r` coordinates of **each token**. Normalize just block `r` with these statistics and its own affine slice. |
| Attention | Scale QK by `1/√64`, softmax over permitted token positions independently per head. Use aligned triangular O after concatenation. |
| FFN | Triangular `H → 4H`, pointwise GPT-2 GELU, triangular `4H → H`. |
| Exit | After the MLP of layer `d`, read the residual state, apply the same hierarchical final norm and the same tied head at every depth. Continue on the unmodified state. |

### How the triangular projection runs

[Section 3.1 of Prefix-LM](https://arxiv.org/pdf/2611.41819#page=4) specifies which blocks can contribute to a linear map. [Appendix C.4](https://arxiv.org/pdf/2611.41819#page=20) describes packed weights, fused kernels and CUDA Graphs for **cascading inference**. The training kernels below are Flame's implementation of the triangular map and its derivatives.

[TriangularLinear](layers.py) allocates parameters for the maximum width. At runtime `k = x.shape[-1] // in_block` selects the active prefix. One-based block row `r` is a contiguous matrix of shape `[out_block, r × in_block]`. At full width each projection stores 78 of 144 block pairs. Optimizer state and checkpoints use this same packed order. QKV output is grouped by head as `[Q₁ K₁ V₁ | Q₂ K₂ V₂ | …]`. A transpose exposes the packed QKV layout without copying the projection output.

By default, the Gaussian standard deviation is `initializer_range` for every row. Setting `row_init_std` assigns each triangular row a standard deviation of `row_init_std / sqrt(r)` at initialization only. Embeddings, the tied output, LayerNorm and optimizer groups stay fixed. See the [initialization and LR study](../../experiments/prefix_lm/width_tuning/README.md).

| [CUDA kernel](fused_linear.py) | Work per output tile |
|---|---|
| Forward | Multiply by the input prefix for this row and add the bias. All rows launch together. |
| Input gradient | Accumulate gradients from the output suffix that used this input block. |
| Weight gradient | Reduce over tokens and write directly to packed storage. Upper tiles return before reading activations. |

The CUDA path uses FP16 or BF16 operands, FP32 accumulation and 64-channel tiles. It requires Triton and input/output block sizes divisible by 64. CPU, FP32, other block shapes and `fuse_triangular_linear=false` use a PyTorch reference that scatters the active weights into a temporary zero-filled matrix and calls `F.linear` once. The [tests](../../tests/test_prefix_lm.py) check outputs, input gradients, parameter gradients and inactive rows. The progressive decoder still projects only the new row with `row()`.

The default `triangular_backend="packed"` uses the kernels in the table. The two widest-only configs select `"cublas"` for full-width training. Triton expands each packed weight into a temporary matrix with an exactly zero upper triangle, and packs only the permitted weight gradients. cuBLAS does extra arithmetic on zeros, but the larger GEMMs ran faster on the A100 at 4,096 tokens. Narrow widths and evaluation still use the packed kernels. The trainable parameters and optimizer state have the same shapes with either backend.

[Hierarchical LayerNorm](fused_norm.py) scans the sums and squared sums over 64-channel blocks in FP32. Backward scans in reverse because each block influences the statistics of all wider prefixes. Before a linear projection it writes directly in the autocast dtype. The final norm keeps the input dtype. Set `fuse_hierarchical_norm=false` to use the PyTorch equations.

## The 64-channel AttnRes query

The control uses standard additive residuals. The other two variants replace residual addition with a read over earlier branch outputs at the **same token**. Each learned query has shape `[K,64]` at maximum width `K`. Widening from `k` to `k+1` activates one new row per read. There are no new tokens, extra token-attention heads beyond the width increment, or separate full queries for each exit pair.

### Sources and consumers

1. The embedding plus position vector is source zero. The first attention sublayer consumes it directly after pre-LN. There is no query for this singleton.
2. For sublayer `m+1` after `m ≥ 1` completed sublayers, mix the available sources with that sublayer’s learned query, apply hierarchical pre-LN, run the branch and save its **raw contribution**. Do not add the mixture back to the contribution.
3. **Full** keeps each raw contribution separately. **Block6** sums consecutive groups of six contributions (three transformer layers). Keep the embedding separate, retain each completed sum and include the current partial sum exactly once when nonempty. Seal a group on its sixth update. Group boundaries are fixed from the bottom at every depth.
4. At each requested depth use a dedicated `q_out[K,64]` shared by all exits. This read adds no source. Continuing to the next layer uses its own query. With `d` layers, one fixed exit uses `2d−1` internal queries plus `q_out`. At full size this gives `24 × 12 × 64 = 18,432` learned scalars. Block6 changes the number of sources, leaving query count unchanged.

Immutable source tuples retain the old partial sums for backward. For Block6 after `m = 5, 6, 7` contributions, the source counts are `2, 2, 3`. Full has `6, 7, 8` respectively.

The [fused reader](fused_attnres.py) accepts 2–32 contiguous CUDA sources and up to 16 blocks of 64 channels. It supports an FP32 embedding with BF16 or FP16 branches. It scans the prefixes and applies a separate depth softmax at each width. Internal readers also return the original source tensors as identity outputs. During backward this lets the kernel add gradients arriving from later readers while computing the current gradient. Query and source derivatives include all wider prefixes through a reverse scan. Other layouts and `fuse_attnres=false` use [the PyTorch equations](attnres.py). The [CUDA tests](../../tests/test_prefix_lm_widest.py) compare both directions with nonzero queries.

### Prefix-safe depth attention

For one reader and one token let `v[j,r]` be the raw 64-vector in source `j`, block `r`. The score for block `r` uses the first `r` query rows and the matching source prefix. Compute the dot product and squared norm once per new block, then scan left to right in FP32.

```text
dot[j,r]   = dot[j,r-1] + inner(q[r], v[j,r])
sq[j,r]    = sq[j,r-1]  + inner(v[j,r], v[j,r])
score[j,r] = dot[j,r] * rsqrt(sq[j,r] / (64*r) + eps)
alpha[:,r] = softmax_over_sources(score[:,r])
mix[r]     = sum_j alpha[j,r] * v[j,r]
```

Both scans start at zero. This is RMS normalization of the key prefix with no learned gain, followed by a query dot product. No extra Q/K/V projections or token-attention scaling enter this equation. Raw values and zero-initialized queries give uniform initial weights. A uniform mean and an additive residual sum have different scales. Check update norms and gradient stability during warmup.

**Why this preserves the prefix.** The score and denominator for `r` contain only blocks `1…r`. Its softmax ranges over sources fixed by depth. Its value read writes only block `r`. Appending a block cannot modify earlier coefficients. Summing partial groups preserves the property. Induction over sublayers, using the triangular maps and hierarchical norms, gives equality with standalone execution. A single softmax computed using the widest query and broadcast back over all blocks would invalidate that induction. Use it as a negative test with nonzero queries.

For example, at `k=2` compute a 64-channel score for block 1 and a 128-channel score for block 2. Reuse the first partial dot and squared norm. Only the second weighted sum consumes the second 64-channel values. A wider forward computes these same first two blocks. This extension adapts the [AttnRes reader, §3](https://arxiv.org/pdf/2603.15031) to the [Prefix-LM invariant, §3.1](https://arxiv.org/pdf/2611.41819v1).
