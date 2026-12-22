# E0 · Width-64 learning rate sweep

E0 tunes the peak learning rate, weight decay and hidden weight initialization for independent width-64 Prefix-LM models. Each trial trains an additive pre-LN model with RoPE for 2.5 billion tokens, including cooldown.

## Usage

From the repository root, run the six-layer sweep with the default settings.

```bash
experiments/prefix_lm/width_tuning/run_w64_pool.sh --run
```

Omit `--run` to preview pending trials. Repeat the command to resume from saved checkpoints. To run all four depths, append `--depths 6 3 9 12`. The six-layer result sets the search centers for the remaining depths.

The [sweep](width_tuning/sweep.py) writes each selection to `exp/prefix_lm/e0_rope/w64_d<L>/best.json`. To run a later depth from another checkout, point `--reference-root` at the directory containing the completed `w64_d6/` and use a separate `--root` for new results.

## Dataset

Reuse an existing corpus by passing `--data` to the launcher. The [trainer](tune_depth.py) needs `train.bin`, `val.bin` and `dataset_manifest.json`. The launcher looks in `datasets/fineweb_edu_50b_gpt2` first, then in the sibling `yoco-flame/datasets/fineweb_edu_50b_gpt2`.

For a fresh checkout, the [builder](prepare_data.py) downloads the [pinned shards](../../configs/prefix_lm/fineweb_edu_50b_gpt2/sources.json) and writes about 100.2 GB to the local dataset directory. Repeat the first command to resume. The second command replays the exact training and validation samples on CPU.

```bash
python experiments/prefix_lm/prepare_data.py
experiments/prefix_lm/width_tuning/run_w64_pool.sh --check-data
```

## Search

All trials use seed 45 for initialization and data order. At depth 6 the search centers are $\eta_c=10^{-3}$ and $\sigma_c=0.02$. For $L\in\{3,9,12\}$ use $\eta_c=\eta_6^*\sqrt{6/L}$ and $\sigma_c=\sigma_6^*$ from the selected six-layer trial. Each depth selects its own LR. The residual coefficient stays at 1.

| Stage | Candidates | New trials per depth |
|---|---|---:|
| A | $\eta_c2^j$ for $j=-3,\ldots,3$ crossed with $\lambda\in\{0.01,\sqrt{0.001},0.1\}$ at $\sigma_c$ | 21 |
| B | Keep the winning decay. At the three nearest eligible A rates including the winner, try $\sigma_c2^{k/2}$ for $k\in\{-2,-1,1,2\}$. Reuse $k=0$ from A. | 12 normally |
| C | If the winning initialization changed, check the two other decays at that LR and initialization. | 0 or 2 |

The depth-6 LR grid is 0.000125, 0.00025, 0.0005, 0.001, 0.002, 0.004 and 0.008. The standard deviations are 0.01, 0.014142…, 0.02, 0.028284… and 0.04. There are **33–35 trials per depth** when three eligible rates remain, or **132–140** for four depths. At an edge B stays inside the grid and uses the closest eligible rates in log space. Fewer than three eligible rates reduce the count. Report an edge winner as the best tested point. Extending the range needs a separate budget.

**Selection.** Rank eligible trials by mean next-token validation cross-entropy after cooldown. Break ties by lower LR, then lower decay, then lower standard deviation. Review training loss and gradient norms before advancing. Record the reason for excluding any unstable trial in its `exclude.txt` and keep exclusions fixed in later stages.

The single-seed design cannot estimate variability across seeds. Stage B can miss interactions outside its three-rate window.

## Model and initialization

The [Prefix-LM architecture, §3.1](https://arxiv.org/pdf/2611.41819#page=4) requires each block row to read only its input prefix, cumulative population statistics in LayerNorm, fixed head sizes with a common causal mask, and additive block contributions to a dense classifier. [Appendix C.5.2](https://arxiv.org/pdf/2611.41819#page=21) preserves the triangular architecture for the independent comparison. E0 materializes just the active prefix. At 64 channels there is one head, so triangular matrices and prefix LayerNorm reduce to the ordinary dense operations. Width transfer needs a separate wider experiment.

The paper does not specify a complete GPT-2 training recipe for this comparison. E0 uses additive pre-LN, one 64-dimensional head per block, a 256-channel GELU FFN per block and one shifted CE objective. It has no attention residuals, CompleteP scaling, distillation or membership adjustment. The shared readout has zero classifier bias. [Model code](../../custom_models/prefix_lm/modeling_prefix_lm.py) · [Projections](../../custom_models/prefix_lm/layers.py) · [RoPE](../../custom_models/prefix_lm/rotary.py)

Let $r$ be the one-based output block row, $q_r=64r/64=r$, and $g_L=\sqrt{6/L}$. The denominator 64 is the proxy width. Within a packed row all live tiles share one Gaussian standard deviation. Write each affine operation as $aWx+b$.

| Parameter | Initial value or raw weight std | $a$ | Peak LR | AdamW decay |
|---|---:|---:|---:|---:|
| Tied token embedding and vocabulary projection | 0.02 | 1 | $\eta$ | $\lambda$ |
| Q, K, V and FFN up | $\sigma/\sqrt r$ | 1 | $\eta/r$ | $\lambda r$ |
| Attention output | $\sigma g_L/\sqrt r$ | 1 | $\eta/r$ | $\lambda r$ |
| FFN down | $2\sigma g_L/\sqrt r$ | 1/4 | $\eta/r$ | $\lambda r$ |
| LayerNorm gain | 1 | — | $\eta$ | $\lambda$ |
| Projection and LayerNorm biases | 0 | — | $\eta$ | $\lambda$ |

At $L=6$, $r=1$ and $\sigma=0.02$, the stored FFN down std is 0.04. Its effective std is 0.01. The forward map is $Wx/4+b$. The bias keeps its full gradient. At width 64 all AdamW groups reduce to the base LR and decay. Wider models use storage-sharing row views with separate AdamW groups after global clipping.

| Layers | Parameters including tied embedding | LR center | $g_L$ |
|---:|---:|---:|---:|
| 6 | 3,516,480 | 0.001 | 1 |
| 3 | 3,366,528 | $\eta_6^*\sqrt{2}$ | 1.414214 |
| 9 | 3,666,432 | $\eta_6^*\sqrt{2/3}$ | 0.816497 |
| 12 | 3,816,384 | $\eta_6^*/\sqrt{2}$ | 0.707107 |

### Training protocol

- **Token and position embeddings.** E0 ties the token embeddings and output weights and initializes them with standard deviation 0.02, following [GPT-2](https://github.com/openai/gpt-2/blob/master/src/model.py#L137-L142). It uses split-half RoPE on Q and K with base 10,000 and no learned position table.
- **Depth initialization.** Apply the GPT-2-inspired inverse-square-root rule to the two residual output weights relative to six layers. This gives $g_6=1$. There is no additional absolute $1/\sqrt{2L}$ factor. The coefficient on each residual update stays 1. The `init_reference_depth` field only controls initialization.
- **Width adaptation.** `mu_elastic_hidden` separately enables the hidden-layer rule from [ShellElastic Table 1](https://arxiv.org/pdf/2610.15124#page=4), including the FFN expansion and row optimizer. The tied head, ordinary Gaussian draws, decay on gains and biases, and width-64 reference are local choices. The original proxy was [width 128](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/proxy/standalone_d128.yaml). Transfer from width 64 remains unverified.
- **Corpus.** E0 uses FineWeb-Edu `sample-100BT` from [Karpathy’s GPT-2 shards](https://huggingface.co/datasets/karpathy/fineweb-edu-100B-gpt2-token-shards/tree/a33f75d78c7f74236fb03754ec1eb3cc77507d64). The [manifest](../../configs/prefix_lm/fineweb_edu_50b_gpt2/dataset_manifest.json) pins the revision, offsets and file hashes. After removing shard headers, skip the first 5,954 training tokens and retain the next 50 billion. Skip the first validation token and retain 99,989,538 tokens. Each 1,024-token window permits attention across EOS.
- **Sampling.** PyTorch initializes weights with seed 45. The [packed loader](../../flame/packed.py) uses NumPy `default_rng(45)` to shuffle blocks of 1,024 windows once, preserving order within each block. Each update interleaves four fixed partitions in accumulation order. Trial index, depth and worker count leave the data order unchanged. Validation uses the first 32,768 windows in file order.
- **Optimizer and budget.** Each update processes 64 microbatches of four windows, totaling 262,144 input tokens and 261,888 shifted targets. Use 9,537 updates or 2,500,067,328 input tokens, 500 warmup steps and a final 954-step linear cooldown. AdamW uses $(0.9,0.95)$, epsilon $10^{-8}$ and global clipping at 1. Validation covers 33,521,664 targets.
- **Cooldown convention.** TorchTitan uses the peak LR on update 8,584, then decreases it linearly to $\eta/954$ on update 9,537. The scheduler reaches zero immediately after that update.
- **Precision.** Use FP32 parameters, BF16 autocast, deterministic external FlashAttention, FLA rotary and fused single-exit CE, compiled blocks and CUDA graph replay. [Reduced-precision BF16 GEMM reductions](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html#reduced-precision-reduction-for-fp16-and-bf16-gemms) are disabled in E0. All trials use compiled evaluation.
