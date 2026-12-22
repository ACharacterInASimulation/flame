# Prefix-LM numerical audit

**22 December 2026 · A100-SXM4-40GB · PyTorch 2.15.0+cu132 · seed 42 unless stated**

The original 64 × 3 and 64 × 12 BF16 runs failed. Large queries and keys made the fused attention backward pass inaccurate. Switching the attention backend at fixed weights changed a complete training gradient by orders of magnitude. Removing the custom Prefix-LM kernels and FLA cross-entropy preserved the effect. The checks establish a mechanism that **amplifies** the instability. The checkpoint archive cannot establish which update started it.

## Evidence for the failure

The original 64 × 3 run used peak LR 0.0037, tuned primarily at 384 channels. The earlier width transfer trials ended at step 3,815 with a different schedule and seeds. The original step-4,288 pre-clip norm was 8.91. It reached 362.72 at step 4,320 and 2,675.99 at step 4,352. Clipping at 1 kept the updates finite. The step-7,680 state is the earliest preserved checkpoint of this failed three-layer trajectory. The twelve-layer run was still learning at step 3,840 and collapsed later. See the [training logs and restart comparisons](WIDTH64_RECOVERY.md).

### Same attention tensors, different backward results

We captured BF16 Q, K, V and the incoming gradient of the attention output on four held-out windows. Each backend received the same numerical inputs. FP32 backends received lossless upcasts of the BF16 tensors. The reference directly evaluates masked softmax, its derivative and the Q, K and V gradients in FP64. In the table, error means the L2 norm of the combined Q and K gradient error divided by the reference norm. Values are ratios, so 1 means 100%.

| Training state | Layer | Q / K RMS | Reference norm | BF16 Flash absolute error | BF16 Flash ratio | BF16 math ratio | FP32 efficient ratio | FP32 math ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 × 3, lower LR, step 4,352 | 2 | 4.90 / 3.82 | 0.09094 | 0.000338 | 0.00372 | 0.00165 | 0.00000467 | 0.00000234 |
| 64 × 3, failed, step 7,680 | 2 | 4,333 / 4,276 | 0.01237 | 8.065 | **652.16** | 0.00165 | 4.904 | 0.0000562 |
| 64 × 12, failed, step 8,583 | 3 | 693 / 645 | 0.11181 | 30.563 | **273.34** | 0.00139 | 0.1346 | 0.000130 |

In exact arithmetic, translating all keys by a shared vector adds a constant to every allowed score in a row. Softmax cancels it, so the key gradients sum to zero over positions. In the second row above, the norm of that sum was **7.575** with BF16 Flash and **0.0000161** with BF16 math. The metric detects numerical error without relying on a small denominator. The value gradient was affected too, with relative errors of 1.371 and 0.00148 respectively. [Per-head measurements](numerics/attention.tsv) include forward errors and all four backends.

[PyTorch's math backend](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) keeps FP32 intermediates for BF16 inputs. [Chen et al.](https://arxiv.org/abs/2609.34272) analyze a related softmax gradient problem in FlashAttention-3. Our experiment isolates the A100 PyTorch backend. It does not establish an identical low-level cause.

### Same next training update

Each row replays all 64 microbatches of the next real update, totaling 262,144 inputs with 261,888 supervised targets. The table gives global pre-clip parameter gradient norms. There is no optimizer step. The BF16 pair changes only the SDPA backend. The FP32 pair also runs the attention input norm, QKV and output projections in FP32. The MLP and classifier retain BF16 autocast throughout.

| Saved weights and next step | BF16 Flash | BF16 math | FP32 efficient | FP32 math |
|---|---:|---:|---:|---:|
| 64 × 12 before collapse, 3,841 | 0.8248 | 0.8252 | 0.8279 | 0.8281 |
| 64 × 3 lower LR control, 4,353 | 1.8588 | 1.8601 | 1.8645 | 1.8645 |
| 64 × 3 FP32 attention control, 4,353 | 1.1916 | 1.1922 | 1.1906 | 1.1907 |
| 64 × 3 failed, 7,681 | **1,882,499** | **0.7878** | 752,470,800 | 0.7670 |
| 64 × 3 failed, 8,584 | 29,778 | 8.0759 | 3,924,418,000 | 1.2908 |
| 64 × 12 failed, 8,584 | **20,557** | **0.6130** | 0.6126 | 0.6126 |

At step 7,681 the BF16 losses were 8.23189 and 8.22986. A small change in loss can hide an enormous backward error. Disabling our fused normalization and projections and replacing FLA with PyTorch CE still gave 1,883,355 versus 0.7879. At twelve layers the same portable comparison gave 22,902 versus 0.6130. **FP32 alone is no guarantee once scores become extreme.** The math backend is the safest diagnostic reference of the GPU paths tested. Reducing gradient error at ruined weights does not restore their loss. [Complete update data](numerics/updates.tsv)

A separate replay used the original compiled trainer. Steps 1 and 32 reproduced the logged CE and norm at their printed precision. Starting from a private copy of step 7,680, all 256 subsequent optimizer steps reproduced the archived step-7,936 model and AdamW state bitwise, including 41 model entries and 120 optimizer tensors. The scheduler and training-data fingerprint matched. This checks reproducibility of the affected interval. A deterministic numerical error can reproduce perfectly.

## Screen of completed models

We screened the 36 available 2.5B endpoints at 10:30 Dubai time. For each checkpoint we forced the same BF16 capture path, including for the selected FP32-attention 64 × 3 control. The scan measures sensitivity to BF16 at those weights. It does not recreate the entire training trajectory. The pooled ratio divides the square root of summed squared Q/K errors across heads and layers by the corresponding pooled FP64 norm. [All 36 endpoints](numerics/endpoints.tsv) · [Second sample](numerics/repeat.tsv) · [Aggregation](numerics/summarize.py)

Seven endpoints had a ratio above 1 on validation windows 0–3. We repeated these and selected controls on windows 16,384–16,387. The rows below show the BF16 Flash ratio. The BF16 math ratio stayed below 0.002 on both sets for every row. CE uses the full validation split.

| Channels × layers | 2.5B CE | First sample | Second sample |
|---|---:|---:|---:|
| 320 × 6 | 4.31331 | 2.980 | 0.923 |
| 384 × 9, control | 3.77416 | 0.058 | 0.041 |
| 384 × 12, control | 3.68900 | 0.037 | 0.035 |
| **448 × 9** | 3.74046 | **3.298** | **3.861** |
| **448 × 12** | 3.78261 | **1.039** | **4.694** |
| **640 × 6** | 3.64068 | **2.814** | **24.391** |
| 640 × 9 | 3.57704 | 1.101 | 0.153 |
| 704 × 12 | 3.49071 | 1.417 | 0.301 |
| **768 × 9** | 3.70249 | **19.806** | **45.947** |

**Interpretation.** Four wider models exceeded 1 on both samples. These are priority candidates for a matched precision check before interpreting depth effects. The 320 × 6 run finished below the quality of the 320 × 3 control (CE 3.99093). Its layer 4, head 3 had Q/K RMS 797/787 on the first sample. All four 384-channel depths completed 2.5B, with CE 3.91173, 3.80466, 3.77416 and 3.68900 in increasing depth order. At the earlier step 8,583 their pooled errors ranged from 1.19% to 4.08%. The evidence does not support declaring any 384-channel model divergent.

This ratio alone cannot establish training failure or success. A downstream layer can corrupt the incoming gradient of an earlier head. Pooling over that large upstream signal can then hide the individual error. For example, the failed 64 × 12 endpoint has a pooled ratio of only 0.012. A tiny true gradient can also inflate a per-head ratio. Use absolute errors, loss history, Q/K magnitude and full-update replays alongside the ratio. On the second sample the failed 64 × 3 layer 2 at step 7,680 still had 7.66 times the reference norm in error with BF16 Flash, versus 0.00158 with BF16 math.

## Does the model match Prefix-LM?

The reference is [Prefix-LM, §§3.1–3.2](https://arxiv.org/pdf/2611.41819#page=4) and the independent triangular baseline in [Appendix C.5.2](https://arxiv.org/pdf/2611.41819#page=21). Our E0 experiment follows §6.2 of the local depth-adaptive proposal. The authors specify the required dependencies. Several GPT-2 implementation and optimizer details are choices in this repository.

| Component | Finding |
|---|---|
| Width and projections | Each width adds one 64-channel head and 256 MLP channels. Block row r reads input blocks 1 through r in QKV, attention output, MLP up and MLP down. At width 64 all four maps reduce to ordinary dense layers. |
| Normalization | Affine pre-LN uses cumulative population moments for the last 64 channels of each prefix, matching Eq. 3. The same rule applies to the final norm. |
| Attention | Per-head Q, K and V share the same prefix. Scores use a shared causal mask and divide by √64. There is no extra Q/K normalization. The grid uses learned positions and contiguous 1,024-token windows. Document isolation is available through explicit segment boundaries and is not used by the grid. |
| Readout | Token embeddings and the bias-free classifier are tied. Single-exit logits use the full active prefix, equivalent to summing Eq. 4. The loss predicts the next token and excludes the last input in each row. |
| Objective | E0 trains one width and depth per model. It uses ordinary CE with no distillation or membership scaling. The optional joint path implements the detached adjacent teachers of Eq. 6 and the width factors in Eq. 7. The paper's main joint recipe uses both. |
| Extensions | Residual and hidden-block Adam epsilon scaling by 3/depth, our LR and the 48-model study are project choices. At depth 3 the multiplier equals one. Attention residuals, weighted depth exits and the joint classifier are outside the failing runs. |

### Kernel and gradient coverage

The [independent implementation](audit_preln.py) constructs each row by hand, normalizes full prefixes with PyTorch LayerNorm, computes explicit causal softmax attention, evaluates tanh GELU, adds both residuals and uses tied shifted CE. It differentiates this FP64 graph without calling production layers. All relative errors below use L2 norms.

* **48 shapes, two precisions.** At initialization we used two sequences of length 17, a 257-token vocabulary and one ignored label. We checked every returned hidden state, the gradient of the initial residual and all 4,512 parameter tensors per precision. Maximum pooled parameter gradient error was 4.62e−7 in FP32 and 0.7751% under BF16 autocast. The worst individual parameter errors were 6.45e−7 and 1.09% or less. [Model results](numerics/models.tsv)
* **Six compiled comparisons.** With the real 50,257-token vocabulary on four 1,024-token validation windows, we tested 64 and 384 channels at depths 3 and 12 with BF16 autocast. We also tested both 64-channel depths with FP32 attention. The largest pooled parameter gradient error was 0.621%. The largest absolute CE difference was below 0.00009. These are initialization comparisons, separate from the trained-state tests.
* **Saved activations.** [Local gradient checks](audit_activations.py) at eight checkpoints cover 92 norm and 168 projection calls. With the same upstream gradients, the maximum norm input-gradient error was 3.92e−6. For projections, rounding operands to the GPU input precision before the FP64 calculation isolates GEMM and packing errors. The maximum forward, input, weight and bias gradient errors were 0.213%, 0.189%, 0.181% and 0.258% respectively. [Per-operation results](numerics/operators.tsv)
* **Tests.** The A100 suite passed 146 tests plus four subtests. Coverage includes packed Triton forward/dX/dW, cuBLAS unpack and gradient repack, hierarchical norm, FLA single-exit CE and padding, cumulative CE in serial and parallel modes, detached HSD, attention residuals with 25 sources and carried gradients, segmented backpropagation, cache widening, membership scaling, accumulation, clipping and the fused AdamW update. [Additional independent tests](../../tests/test_prefix_lm_numerics.py)

These checks cover sampled shapes, checkpoints and first derivatives. They cannot guarantee every possible input, hardware path or future Torch/Triton build.

### Two fixes in the checkout

1. Subtraction of raw moments was inaccurate on nearly constant inputs with a large common offset. On a CPU example with mean 100 and standard deviation 0.05, the output error exceeded the norm of the correct output. The [portable implementation](../../custom_models/prefix_lm/layers.py), [Triton kernel](../../custom_models/prefix_lm/fused_norm.py) and [progressive decoder](../../custom_models/prefix_lm/progressive.py) now subtract a common origin determined only by the first block. Mixed-sign first blocks keep the original arithmetic. The backward pass uses the same shifted coordinates.
2. Explicitly loading a low-precision checkpoint with FP32 attention previously caused a matrix dtype error. Attention now promotes the low-precision parameters for the FP32 projection and preserves the residual stream dtype. Tests cover FP16 and BF16 parameters, narrow and full widths, and progressive decoding.

Neither explains the observed divergence. The trainer keeps FP32 parameters. All 260 saved-activation checks, 96 short-sequence model comparisons and six compiled comparisons produced identical recorded metrics before and after the fixes. The running study retains its frozen source. No checkpoints or reservations were changed.

## Precision and public code

**Recommendation for the study.** Keep FP32 master parameters, residual accumulation and optimizer state. BF16 autocast for the MLP and classifier is supported by these checks. At width 64, if the common LR must stay at 0.0037, use FP32 attention from initialization as the controlled comparison. The same-LR 64 × 3 restart reached validation CE 4.99528 at 2.5B and 4.82467 at 5B. BF16 with LR 0.0024 reached 4.92973 at 2.5B. It has no 5B result. Neither control demonstrates transfer to all depths. Keep the failed controls and label any replacement recipe separately.

For suspect models, compare a matched run with PyTorch math SDPA and the original BF16 projections first. This isolates the backend without simultaneously changing QKV precision or LR. Math SDPA may use more memory and time. The `--fp32-attention` training switch controls branch precision and leaves backend selection to PyTorch. Use the forced math backend in the replay to distinguish those effects. There is no evidence here that fully FP32 training is necessary. Adding Q/K normalization would be a separate architecture experiment.

| Source | What could be verified |
|---|---|
| [Prefix-LM training, Appendix C.1](https://arxiv.org/pdf/2611.41819#page=18) and [cascaded inference, C.4](https://arxiv.org/pdf/2611.41819#page=20) | The authors give FP16 storage with FP32 accumulation for attention and logits for cascaded **inference**. I could not verify a GPT-2 training dtype or find an official public training implementation. The main larger-model LR in C.1 does not establish a GPT-2 LR. |
| [μ-Elastic / ShellElastic](https://jincan333.github.io/ShellElastic_page/) | [Released trainer](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/elastic/train/trainer.py#L224-L237) uses BF16 autocast. [Shell attention](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/elastic/models/shell.py#L187-L237) normalizes Q and K per head and applies rotary positions. Its [scale-one config](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/scale1/shellelastic.yaml#L7-L22) also uses gating and RMS normalization. |
| Avi Trost and collaborators, [Fully Nested Transformers](https://openreview.net/forum?id=yv7Ie3UzlA), ICML 2026 AdaptFM | [StairFormer code](https://github.com/SprocketLab/fully-nested-transformers) uses [BF16 by default in its training launcher](https://github.com/SprocketLab/fully-nested-transformers/blob/38b8cd76d35cbcc0bbd1436266fd9109c7ad2337/scripts/run_d24_sumflops_experiment.py#L165-L174) and [selects BF16 on A100](https://github.com/SprocketLab/fully-nested-transformers/blob/38b8cd76d35cbcc0bbd1436266fd9109c7ad2337/nanochat/common.py#L13-L31), unless overridden. Its [attention](https://github.com/SprocketLab/fully-nested-transformers/blob/38b8cd76d35cbcc0bbd1436266fd9109c7ad2337/nanochat/gpt_nested.py#L553-L584) uses rotary positions and RMS-normalized Q and K scaled by 1.2. |

Both released projects have materially different score distributions. Their use of BF16 cannot establish stability for the unnormalized GPT-2 attention in this grid.

## Reproduce

Run from the repository root with the project's Python environment, FLA and Triton on an A100. Set `DATA` to the packed FineWeb-Edu directory containing `train.bin`, `val.bin` and its manifest. The commands below read the saved checkpoints and never update parameters in those checkpoints.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_DEFAULT_FP_FUSION=1
grid=exp/prefix_lm/individual/grid-s42
diag="$grid/diagnostics/width64"
bad="$diag/s42-7680/resume.pt"
control="$diag/recovery-s42/bf16-lr0.0024/snapshots/step-4352.pt"
deep="$grid/S01x12-completep-lr0.0037-s42/2.5B/step-8583.pt"

python -m pytest -q tests/test_prefix_lm*.py
python -m experiments.prefix_lm.audit_preln
python -m experiments.prefix_lm.audit_preln --data "$DATA" --widths 1 6 --depths 3 12 --compile-blocks
python -m experiments.prefix_lm.audit_preln --data "$DATA" --widths 1 --depths 3 12 --compile-blocks --fp32-attention
python -m experiments.prefix_lm.audit_activations "$DATA" "$bad" "$control" "$deep"
python -m experiments.prefix_lm.check_attention_precision --compare-backends "$DATA" "$bad" "$control" "$deep" > heads.tsv
python experiments/prefix_lm/numerics/summarize.py heads.tsv
python -m experiments.prefix_lm.check_attention_precision --compare-backends --next-update-seed 42 "$DATA" "$bad" "$control" "$deep"
python -m experiments.prefix_lm.check_attention_precision --compare-backends --next-update-seed 42 --portable "$DATA" "$bad" "$control" "$deep"
```

For the endpoint scan, supply the `2.5B/resume.pt` files named in the endpoint table in place of the sample paths. For the second sample add `--validation-offset 16384`. The new tests and replay tools live in the checkout. The separate bitwise check used the grid's frozen source with the original training config and a private copy of the optimizer state.
