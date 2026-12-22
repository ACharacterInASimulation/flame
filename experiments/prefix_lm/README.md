# E0 · Width-64 learning rate sweep

E0 tunes the peak learning rate, weight decay and hidden weight initialization for independent width-64 Prefix-LM models. Each trial trains an additive pre-LN model with RoPE for 2.5 billion tokens, including cooldown.

## Usage

From the repository root, run the six-layer sweep with the default settings.

```bash
experiments/prefix_lm/width_tuning/run_w64_pool.sh --run
```

Omit `--run` to preview pending trials. Repeat the command to resume from saved checkpoints. To run all four depths, append `--depths 6 3 9 12`. The six-layer result sets the search centers for the remaining depths.

The [trainer](tune_depth.py) expects GPT-2-tokenized FineWeb-Edu at `../yoco-flame/datasets/fineweb_edu_50b_gpt2` by default. Use `--data` for a different location. The [sweep](width_tuning/sweep.py) writes the selected configuration to `exp/prefix_lm/e0_rope/w64_d<L>/best.json` for each depth $L$.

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
- **Data.** The trainer reads the contiguous GPT-2-tokenized FineWeb-Edu stream. It treats each 1,024-token window as one causal sequence, allowing attention across EOS within a window. The model also supports isolated packed documents when offsets are supplied. The binary stream here has no explicit document offsets.
- **Optimizer and budget.** Each update processes 64 microbatches of four windows, totaling 262,144 input tokens and 261,888 shifted targets. Use 9,537 updates or 2,500,067,328 input tokens, 500 warmup steps and a final 954-step linear cooldown. AdamW uses $(0.9,0.95)$, epsilon $10^{-8}$ and global clipping at 1. Score the first 32,768 validation windows, with 33,521,664 targets. Keep the test range separate.
- **Cooldown convention.** TorchTitan uses the peak LR on update 8,584, then decreases it linearly to $\eta/954$ on update 9,537. The scheduler reaches zero immediately after that update.
- **Precision.** Use FP32 parameters, BF16 autocast, deterministic external FlashAttention, FLA rotary and fused single-exit CE, compiled blocks and CUDA graph replay. [Reduced-precision BF16 GEMM reductions](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html#reduced-precision-reduction-for-fp16-and-bf16-gemms) are disabled in E0. Arbitrary attention masks still use PyTorch SDPA. CPU, FP64 and per-example positions use a PyTorch rotary implementation.

## Verification on A100

The [independent reference](audit_preln.py) explicitly multiplies packed rows, normalizes each whole prefix, applies complex-valued RoPE, constructs the causal softmax, computes the tied CE and uses FP64 autograd. The comparison includes every hidden state, the input gradient and every trainable parameter gradient. The audit prints tab-separated results and uses head count for `width`. Multiply by 64 to recover channels. The `params` column counts trainable tensors.

| Initialization check, seed 42 | Shapes | Max absolute CE difference | Max relative L2 error over the full parameter gradient | Max relative L2 error for one tensor |
|---|---:|---:|---:|---:|
| FP32, synthetic 2 × 17 | 48 | 7.41e-7 | 5.36e-7 | 8.13e-7 |
| BF16, synthetic 2 × 17 | 48 | 0.001493 | 0.979% | 1.810% |
| Compiled BF16, validation 4 × 1,024, full vocabulary | 48 | 0.000237 | 0.636% | 0.937% |
| Same, width 64 only | 4 | 0.0000475 | 0.434% | 0.785% |

With reduced-precision reductions enabled, the full-length maxima were 1.32% for the full gradient and 5.42% for one tensor. At width 192, depth 6, replacing the final LayerNorm with the portable version left its gain gradient error at 5.42%. With identical input and upstream gradient the isolated fused gain gradient agreed with FP64 to $5.1\times10^{-8}$ relative error. Disabling reduced-precision reductions cut the worst tensor difference at this shape to 0.86%.

The [model tests](../../tests/test_prefix_lm_e0.py) cover initialization, gradients, AdamW updates, checkpoint loading and inference. The [sweep tests](../../tests/test_prefix_lm_e0_sweep.py) verify selection using synthetic results. A three-update replay on the training stream matched uninterrupted training bit for bit.

All trials use compiled evaluation. After a save and reload, compiled validation CE matched exactly on eight windows at widths 64 and 192. Switching the width-64 model to eager BF16 changed the mean by 0.000254 nats.

These checks cover initialization and short replays. For instability later in training, the [attention check](check_attention_precision.py) compares attention gradients against FP64, and the [activation audit](audit_activations.py) isolates LayerNorm and projection errors.
