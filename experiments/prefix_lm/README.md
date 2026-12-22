# E0 · Width-64 learning rate tuning

Start at **six layers**. Each trial trains one independent additive pre-LN model with RoPE for 2,500,067,328 input tokens, including cooldown. Select the learning rate, weight decay and hidden initialization using one seed. Then repeat at 3, 9 and 12 layers.

[Search grid](#search) · [Initialization](#model-and-initialization) · [Verification](#verification-on-a100)

The [GPU pool](width_tuning/run_w64_pool.sh) and the four single-GPU scripts share [the search code](width_tuning/sweep.py) and [the individual trainer](tune_depth.py). They run inside an allocation and do not submit Slurm jobs.

## One node with any number of GPUs

Run the [pool launcher](width_tuning/pool.py) **once** from a single Slurm task with access to the allocated GPUs. It starts one independent trial per visible GPU. A free GPU takes the next pending candidate immediately. The child processes each see one GPU, preserving the device IDs and ordering in `CUDA_VISIBLE_DEVICES`. The batch remains 262,144 input tokens per trial per update, regardless of worker count. The trainer's four logical data replicas preserve input order inside each process.

From the Flame root, preview the queue first. The second command starts Stage A on the allocated GPUs.

```bash
pool=experiments/prefix_lm/width_tuning/run_w64_pool.sh
"$pool" --depth 6 --stage A
"$pool" --depth 6 --stage A --run
```

On a three-GPU allocation no GPU flag is needed. Use `--gpus 3` to cap a larger allocation at its first three visible GPUs. With equal runtimes, 21 Stage A trials take seven rounds on three GPUs and six rounds on four. Stage B normally takes four rounds on three GPUs. Stage C runs zero or two trials.

Use `--depth 6 --run` to finish all remaining stages at depth 6. Then use `--depths 3 9 12 --run` to share one queue across the other depths. For the full sequence in one invocation, use `--depths 6 3 9 12 --run`. The six-layer selection must finish before any other depth starts. Each subsequent depth advances to B or C when its own results are ready.

The pool writes `pool.jsonl` under the chosen output root and appends to the same per-candidate logs as the single-GPU scripts. A failed trial blocks selection for its depth. The pool continues other eligible work and exits with an error. Review the failure, then repeat the same command, even on a different GPU count. Valid results are skipped and `resume.pt` is reused. If a process stopped before its first checkpoint, inspect and move the incomplete trial directory aside before retrying. To exclude a failed candidate, use the documented `exclude.txt` procedure below. One pool owns a results root at a time, so avoid mixing it with array workers there.

## Single-GPU and array launchers

From the Flame root, these commands only preview the search. The other depths wait until the six-layer results are available.

```bash
dir=experiments/prefix_lm/width_tuning
"$dir/run_w64_d6.sh" --stage A
"$dir/run_w64_d3.sh"
"$dir/run_w64_d9.sh"
"$dir/run_w64_d12.sh"
```

Inside an allocation, give each process one visible A100. To run one candidate, append `--stage A --index 1 --run`. Indices start at one. To run a whole stage sequentially, use `--stage A --run`, then B and C. To execute all remaining stages for one depth in order, use `--run` alone. Only launch one worker per candidate. For example, a 21-task array can supply `--stage A --index "$SLURM_ARRAY_TASK_ID" --run` with indices 1 through 21.

The default corpus is `../yoco-flame/datasets/fineweb_edu_50b_gpt2` and results go under `exp/prefix_lm/e0_rope/w64_dL`. Set `--data` and `--root` consistently across depths. The scripts use `PYTHON`, the local `.venv`, or `python3`, in that order. Use an environment with the project's FLA rotary and fused CE modules and external `flash-attn`.

Each trial records `trial.json`, `config.json`, a log, resumable optimizer and model state, per-window validation losses and `result.json`. Repeating a command skips compatible endpoints and resumes from `resume.pt`. A missing result blocks dependent stages. Review training CE and pre-clip gradient norms, especially at high LR. To reject a collapsed or failed trial, record the reason in that trial's `exclude.txt` before advancing. A finite late loss can conceal instability. Keep exclusions fixed once the next stage begins. Change the output root to redo a selection. A completed stage C writes `best.json`. Later depths recompute the six-layer selection from the underlying trials and check the dataset, validation and training fingerprints.

## Search

Every trial uses seed 45, including the data order. At depth 6 the search centers are $\eta_c=10^{-3}$ and $\sigma_c=0.02$. For $L\in\{3,9,12\}$ use $\eta_c=\eta_6^*\sqrt{6/L}$ and $\sigma_c=\sigma_6^*$ from the selected six-layer trial. The LR relation centers a search. It does not scale a residual connection or fix the winning LR.

| Stage | Candidates | New trials per depth |
|---|---|---:|
| A | $\eta_c2^j$ for $j=-3,\ldots,3$ crossed with $\lambda\in\{0.01,\sqrt{0.001},0.1\}$ at $\sigma_c$ | 21 |
| B | Keep the winning decay. At the three nearest eligible A rates including the winner, try $\sigma_c2^{k/2}$ for $k\in\{-2,-1,1,2\}$. Reuse $k=0$ from A. | 12 normally |
| C | If the winning initialization changed, check the two other decays at that LR and initialization. | 0 or 2 |

The depth-6 LR grid is 0.000125, 0.00025, 0.0005, 0.001, 0.002, 0.004 and 0.008. The standard deviations are 0.01, 0.014142…, 0.02, 0.028284… and 0.04. There are **33–35 trials per depth** when three eligible rates remain, or **132–140** for four depths. At an edge B stays inside the grid and uses the closest eligible rates in log space. Fewer than three eligible rates reduce the count. Report an edge winner as the best tested point. Extending the range needs a separate budget.

Rank all eligible trials through the current stage by the mean next-token validation CE after cooldown. Break exact ties by smaller LR, decay, then standard deviation. This is a staged search with one seed. It can miss interactions outside B's three-rate window and cannot estimate seed uncertainty.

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

### Decisions the papers leave open for this project

- **Token and position embeddings.** Follow [OpenAI GPT-2](https://github.com/openai/gpt-2/blob/master/src/model.py#L137-L142) for tied token weights and std 0.02. Keep the agreed RoPE change, with split-half rotations on Q and K only and base 10,000. E0 has no learned position table. Legacy configs retain their original learned positions.
- **Depth initialization.** Apply the GPT-2-inspired inverse-square-root rule to the two residual output weights relative to six layers. This gives $g_6=1$. There is no additional absolute $1/\sqrt{2L}$ factor. The coefficient on each residual update stays 1. The `init_reference_depth` field only controls initialization.
- **Width adaptation.** `mu_elastic_hidden` separately enables the hidden-layer rule from [ShellElastic Table 1](https://arxiv.org/pdf/2610.15124#page=4), including the FFN expansion and row optimizer. The tied head, ordinary Gaussian draws, decay on gains and biases, and width-64 reference are local choices. The original proxy was [width 128](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/proxy/standalone_d128.yaml). Transfer to our widths remains unverified.
- **Data.** The trainer reads the contiguous GPT-2-tokenized FineWeb-Edu stream. It treats each 1,024-token window as one causal sequence, allowing attention across EOS within a window. The model also supports isolated packed documents when offsets are supplied. The binary stream here has no explicit document offsets.
- **Optimizer and budget.** Use 64 microbatches of four windows on one GPU per update. That is 262,144 input tokens and 261,888 shifted targets per update. Use 9,537 updates or 2,500,067,328 input tokens, 500 warmup steps and a final 954-step linear cooldown. AdamW uses $(0.9,0.95)$, epsilon $10^{-8}$ and global clipping at 1. Score the first 32,768 validation windows, with 33,521,664 targets. Keep the test range separate.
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

The [regression tests](../../tests/test_prefix_lm_e0.py) cover active and inactive gradients of individual exits, per-row initialization, tied weights, optimizer math, checkpoint loading, packed masks, head caches, progressive widening and FLA rotary backward. A three-update depth-6 check on the real stream matched an interrupted and resumed run bit for bit. [Launcher tests](../../tests/test_prefix_lm_e0_sweep.py) use synthetic results. No full sweep is part of this audit.

Keep the evaluation mode consistent. After a Hugging Face save and reload, compiled mean validation CE matched exactly on eight windows at widths 64 and 192. The width-64 weights matched bit for bit. Switching that model to eager BF16 changed its mean by 0.000254 nats. All sweep candidates use compiled evaluation.

These are initialization and short replay checks. They cannot rule out late BF16 attention backward errors under extreme Q/K growth. The matrix reduction setting does not change the FlashAttention kernel. For a suspect checkpoint, `check_attention_precision` compares post-RoPE Q/K/V and the same upstream gradient with an FP64 attention reference. Use [audit_activations.py](audit_activations.py) to isolate LayerNorm and projection errors. Set `checkpoint` to the desired `resume.pt` path for the last two commands.

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python -m experiments.prefix_lm.audit_preln --e0
data=../yoco-flame/datasets/fineweb_edu_50b_gpt2
.venv/bin/python -m experiments.prefix_lm.audit_preln --e0 --compile-blocks --data "$data"
.venv/bin/python -m experiments.prefix_lm.audit_activations "$data" "$checkpoint"
.venv/bin/python -m experiments.prefix_lm.check_attention_precision "$data" "$checkpoint" --compare-backends
```
