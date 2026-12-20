# PrefixLMForCausalLM design

[Project](../../experiments/prefix_lm/README.md) · [Model config](../../configs/prefix_lm/gpt2_small.json) · [Experiment plan](../../experiments/prefix_lm/PROTOCOL.md)

**Contract.** For a fixed token history, mask, positions and weights, evaluating width `k` through layer `d` must reproduce the first `64k` channels of the corresponding full pass. A deeper or wider computation may add information to its own logits. It must leave every previously computed hidden block and KV head intact. This is width-prefix invariance for a causal LM. The attention mask stays causal throughout.

## Files to implement

These are future files and interfaces. This directory currently contains the design only.

| Path relative to the repository | Responsibility |
|---|---|
| `custom_models/__init__.py` | Import the new package for registration in training and both checkpoint converters. Also makes `find_packages()` discover the package. |
| `custom_models/prefix_lm/__init__.py` | Register `prefix_lm` with `AutoConfig`, `AutoModel` and `AutoModelForCausalLM` following [SBA](../sba/__init__.py). |
| `custom_models/prefix_lm/config_prefix_lm.py` | `PrefixLMConfig(PretrainedConfig)`. Validate dimensions, masks, ordered exit sets, objective and residual mode. Serialize all choices. |
| `custom_models/prefix_lm/layers.py` | `TriangularLinear`, `HierarchicalLayerNorm`, nested causal MHA and GELU MLP. Provide a dense masked reference and a block-row implementation. |
| `custom_models/prefix_lm/attnres.py` | `SourceState` and `PrefixAttnRes`. Append raw branch outputs, read depth weights and optionally emit detached diagnostics. |
| `custom_models/prefix_lm/readout.py` | Shared final norm, tied cumulative projection, tiled CE and optional detached adjacent teachers. |
| `custom_models/prefix_lm/modeling_prefix_lm.py` | `PrefixLMModel`, `PrefixLMBlock` and `PrefixLMForCausalLM`. Orchestrate fixed and joint execution, initialize parameters and manage fixed-exit cache. |
| `experiments/prefix_lm/plan.py` | Resolve the [study](../../configs/prefix_lm/study.json) into distinct run folders, JSON, TOML, provenance and cooldown dependencies. |
| `experiments/prefix_lm/evaluate.py`, `diagnostics.py`, `frontier.py` | Collect token losses, time fixed exits, run E2 probes and compute E1/E3/E4 comparisons. |
| `tests/prefix_lm/test_{layers,attnres,exits,loss,cache,resume}.py` | CPU correctness first, then mixed-precision and distributed integration checks. |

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

Start with independent Q/K/V projections to avoid mixing head order in a fused tensor. With a dense backing parameter multiply by a structural mask **on every forward**, then slice active rows and columns. Upper blocks must have zero gradient and zero functional effect after an optimizer step or restore. For the packed path, store row `r` as `[out_block, r × in_block]`. Its output must match the reference. The dense masked path still executes the zero tiles.

## The 64-channel AttnRes query

Start with standard additive residuals as the control. The other two variants replace residual addition with a read over earlier branch outputs at the **same token**. Each learned query has shape `[K,64]` at maximum width `K`. Widening from `k` to `k+1` activates one new row per read. There are no new tokens, extra token-attention heads beyond the width increment, or separate full queries for each exit pair.

### Sources and consumers

1. The embedding plus position vector is source zero. The first attention sublayer consumes it directly after pre-LN. There is no query for this singleton.
2. For sublayer `m+1` after `m ≥ 1` completed sublayers, mix the available sources with that sublayer’s learned query, apply hierarchical pre-LN, run the branch and save its **raw contribution**. Do not add the mixture back to the contribution.
3. **Full** keeps each raw contribution separately. **Block6** sums consecutive groups of six contributions (three transformer layers). Keep the embedding separate, retain each completed sum and include the current partial sum exactly once when nonempty. Seal a group on its sixth update. Group boundaries are fixed from the bottom at every depth.
4. At each requested depth use a dedicated `q_out[K,64]` shared by all exits. This read adds no source. Continuing to the next layer uses its own query. With `d` layers, one fixed exit uses `2d−1` internal queries plus `q_out`. At full size this gives `24 × 12 × 64 = 18,432` learned scalars. Block6 changes the number of sources, leaving query count unchanged.

Use immutable source lists or tuples during autograd. Replacing a partial sum must preserve earlier values needed for backward. For Block6 after `m = 5, 6, 7` contributions, the source counts are `2, 2, 3`. Full has `6, 7, 8` respectively.

### Prefix-safe depth attention

For one reader and one token let `v[j,r]` be the raw 64-vector in source `j`, block `r`. The score for block `r` uses the first `r` query rows and the matching source prefix. Compute the dot product and squared norm once per new block, then scan left to right in FP32.

```text
dot[j,r]   = dot[j,r-1] + inner(q[r], v[j,r])
sq[j,r]    = sq[j,r-1]  + inner(v[j,r], v[j,r])
score[j,r] = dot[j,r] * rsqrt(sq[j,r] / (64*r) + eps)
alpha[:,r] = softmax_over_sources(score[:,r])
mix[r]     = sum_j alpha[j,r] * v[j,r]
```

Both scans start at zero. This is RMS normalization of the key prefix with no learned gain, followed by a query dot product. No extra Q/K/V projections or token-attention scaling enter this equation. Use raw values. Zero-initialize the query rows so that weights begin uniform. A uniform mean and an additive residual sum have different scales. Check update norms and gradient stability during warmup.

**Why this preserves the prefix.** The score and denominator for `r` contain only blocks `1…r`. Its softmax ranges over sources fixed by depth. Its value read writes only block `r`. Appending a block cannot modify earlier coefficients. Summing partial groups preserves the property. Induction over sublayers, using the triangular maps and hierarchical norms, gives equality with standalone execution. A single softmax computed using the widest query and broadcast back over all blocks would invalidate that induction. Use it as a negative test with nonzero queries.

For example, at `k=2` compute a 64-channel score for block 1 and a 128-channel score for block 2. Reuse the first partial dot and squared norm. Only the second weighted sum consumes the second 64-channel values. A wider forward computes these same first two blocks. This proposal adapts the [AttnRes reader, §3](https://arxiv.org/pdf/2603.15031) to the [Prefix-LM invariant, §3.1](https://arxiv.org/pdf/2611.41819v1).

## Readout, losses and cache

- Use a bias-free `lm_head.weight` tied to the token embedding. For normalized block `u[d,r]` and embedding columns `E_r`, compute `z[d,k] = Σ_{r≤k} E_r u[d,r]`. Restart the logit sum at each supervised depth. A fixed exit can directly project its first `H` channels. The matching cumulative logits must agree with that direct projection.
- Receive `input_ids, labels, position_ids, cu_seqlens` as in [flame/train.py](../../flame/train.py). [The collator](../../flame/data.py) clones unshifted inputs. Match `logits[:, :-1]` to `labels[:, 1:]` once, ignoring `-100`. Aggregate loss sums and valid target counts before division. Initial runs use full fixed-length chunks, no padding and `cu_seqlens=None`. Reject packed variable length until segment masks, position resets and boundary labels are implemented.
- For each arm use `Σ_d (d / Σ_e e) · mean_k CE(z[d,k], y)` over that arm’s exit sets. The joint weights are 0.1, 0.2, 0.3 and 0.4, split equally over 12 widths at each depth. Emit one differentiable scalar `output.loss`. Flame already divides by gradient accumulation steps. Detach per-exit metrics independently.
- Keep training memory bounded. A single BF16 `[4,1024,48,50257]` logit tensor occupies about 18.4 GiB before gradients. Tile over 128 token positions per depth, accumulate FP32 logits by width and checkpoint the tiled loss or use a recomputing backward. A loop retaining every CE graph would keep most activations alive. Verify gradients against an explicit tiny reference. Report recomputation separately.
- At inference require one `(k,d)` and return its logits. Cache one K/V pair per active layer with layout `[batch,k,history,64]`. AttnRes sources are transient across depth for the current token or prefill tile. They are separate from the temporal KV cache. Reject changing the exit mid-history unless exact missing states are rebuilt. A fixed exit needs no backfilling.

## Flame integration and acceptance

Use `base_model_prefix="model"`, `model.embeddings`, `model.layers`, `model.norm` and `lm_head` for [parallelization](../../flame/models/parallelize_fla.py). Flame constructs on `meta` and calls `to_empty` then `post_init`. Explicitly restore initialized weights, unit norm gains, zero biases, zero queries, structural masks and weight ties. Initialize shared projections identically across residual variants, without consuming extra RNG for queries. Keep the scale consistent across depths for E0. Record the initialization recipe before comparison with external checkpoints.

Register via `import custom_models`. Training and [DCP → HF](../../flame/utils/convert_dcp_to_hf.py) already import it. Add the import to [HF → DCP](../../flame/utils/convert_hf_to_dcp.py) before loading a custom checkpoint. The current [train.sh](../../train.sh) preflight imports only `fla` and copies a subset of the tree. The planned launcher should invoke `torchrun --nproc-per-node=8 -m flame.train --job.config_file <resolved.toml>` directly from the repository root and archive the config and source revision. Use the fork’s pinned TorchTitan revision `0b44d4c` and its CI dataset constraint `datasets>=3.3,<4` for the first integration test. Start with data parallelism only. Avoid a full-width fused norm or single-head fused loss.

| Check | Acceptance condition |
|---|---|
| Layer reference | Dense masked and packed outputs and gradients agree. Perturb future blocks and future tokens. Earlier channels and earlier token outputs remain unchanged. |
| AttnRes | Compare the scans with explicit per-prefix RMS/dot/softmax for random **nonzero** queries. Check uniform initialization, partial groups, local source count and shared final query. |
| Exit equality | All 48 fixed runs agree with their shared-pass slices in hidden states, K/V and corresponding logits. Test full and grouped mixing plus additive. Compare FP32 first with `atol=1e-5` and `rtol=1e-4` on small inputs. |
| Loss | Weighted shared gradients match the weighted sum of individual gradients, including the tied head. Test padding labels, one-step shift, a final partial tile and zero inactive gradients. |
| Decode | Compare prefill plus token-by-token cache updates with causal recomputation at a fixed exit. Verify shape, cache size and rejection of incompatible history. |
| Integration | Reload JSON and DCP, verify ties and masks after export, reproduce next batch and LR on resume, then run a two-rank smoke test with finite loss and gradients. |
