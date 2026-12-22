# μ-Elastic and independently trained Prefix-LMs

**Follow-up on 22 December.** The [per-width study](width_tuning/README.md) adds an initialization-only control, 12-width CPU measurements and a separate LR search design. The common-rate recommendation below describes the original grid. The new study treats transfer as a hypothesis to test.

**The triangular fan-in calculation matches exactly. The full training parameterization differs.** Keep the [48 independent models](INDIVIDUAL.md) on the agreed common-LR recipe. A separate single-exit experiment could test the hidden projection rules. The existing calibration offers no test of μ-Elastic.

## Which model is being compared?

A model with $k$ heads and $D$ layers has **one** loss at $(k,D)$. Every shape has its own trainable parameters. We checked both launch snapshots and all 16 saved budget configs for the eight calibration trials. They match the [individual launcher](tune_depth.py), the [triangular layers](../../custom_models/prefix_lm/layers.py) and the [single-exit CE path](../../custom_models/prefix_lm/readout.py). Membership normalization is off. [Prefix-LM Appendix C.5.2](https://arxiv.org/pdf/2611.41819#page=21) likewise retains the triangular mask for its independently trained controls.

[ShellElastic distinguishes structural boundaries from supervised widths](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/elastic/models/shell.py#L345-L409). The corresponding settings for our connectivity are `base_width=64`, `supported=[1,...,k]` and `trained=[k]`. In paper notation $S=\{1,\dots,k\}$ and $A_\tau=\{k\}$. Each block $r\le k$ has a path to the single loss. The sum over trained exits in [Appendix C.2, Step 6](https://arxiv.org/pdf/2610.15124#page=24) has one term. No cross-width gradient alignment argument or split classifier is needed.

| Architecture | Connectivity at the input to a hidden projection | Loss |
|---|---|---|
| [ShellElastic, first scale](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/scale1/shellelastic.yaml) | Dense 512-channel core, then 128-channel groups | Five widths |
| [Their StairFormer baseline](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/stairformer/stairformer.yaml) | Equal triangular groups of 208 channels, two 104-channel heads per group | Five widths |
| [Their standalone 384-channel model](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/scale1/standalone_d384.yaml) | One dense 384-channel group, six 64-channel heads | One width |
| Our independent 384-channel model | Six triangular groups of 64 channels, one head each | One width |

In our six-head example, the six QKV output blocks read 64, 128, 192, 256, 320 and 384 channels respectively. Using `supported=[6]` with a 64-channel base would create one dense group. Using one width multiplier for the whole matrix would miss this variation within a single model.

## What carries over from the proof?

[Appendix B](https://arxiv.org/pdf/2610.15124#page=21) establishes prefix preservation for fixed weights. Block-local biases, cumulative LayerNorm, whole attention heads, elementwise GELU and residual addition all preserve that property. Separately trained checkpoints can still learn different weights. Prefix preservation alone says nothing about the size of an AdamW update.

For [Appendix C.1–C.2](https://arxiv.org/pdf/2610.15124#page=23), take $n=64r$, a fixed proxy width $d_0$ and $q_r=n/d_0$. Write a row's output as $y=aWx+b$. The following is the **candidate** hidden-weight rule from [Table 1](https://arxiv.org/pdf/2610.15124#page=4). In the current experiments all four projection matrices start at standard deviation 0.02 and every group uses the same peak rate and decay.

| Projection | Number of inputs $N$ | Multiplier $a$ | Nominal weight std | Peak LR | AdamW decay |
|---|---:|---:|---:|---:|---:|
| QKV, attention output, FFN up | $n$ | 1 | $\sigma_0/\sqrt{q_r}$ | $\eta_0/q_r$ | $\lambda_0 q_r$ |
| FFN down | $4n$ | $1/4$ | $2\sigma_0/\sqrt{q_r}$ | $\eta_0/q_r$ | $\lambda_0 q_r$ |

**Initialization, A1–A2.** For centered independent weights with variance $v$ independent of input $x$, the conditional variance of one output coordinate is $a^2 v\lVert x\rVert^2$. Both rows give

$$
\mathrm{Var}(y_j\mid x)=\sigma_0^2 d_0\,\frac{\lVert x\rVert^2}{N}.
$$

This equality uses the actual variance. The authors truncate their normal draws at three standard deviations, introducing a common constant if using nominal scales. Each of our hidden projections has fresh weights at initialization. The remaining requirement is that the mean square of its inputs stays bounded and nonvanishing across widths. Cumulative LayerNorm normalizes each new block using its prefix statistics. It does not force the RMS of the concatenated vector to be exactly one.

**One direct update, A3–A4.** Hold $x$ fixed. If Adam's normalized update has order-one coordinates and aligns with $x$ as assumed in the paper, the adaptive contribution has magnitude

$$
|\Delta y_j|=\Theta(a N \eta_0/q_r)=\Theta(\eta_0 d_0).
$$

The shrink factor is exactly $1-\eta_0\lambda_0$ at peak LR. The alignment assumption concerns the actual batch gradient. A single supervised exit removes the sum across exits, but cancellation across tokens, clipping, small gradients and Adam epsilon still matter. The result describes orders of magnitude for a direct matrix update. It gives neither equal finite-width changes nor an optimal LR for a full training run.

## Where the architecture differs

The [authors' attention and MLP](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/elastic/models/shell.py#L187-L283) and [training configuration](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/scale1/shellelastic.yaml) differ from [our model](../../custom_models/prefix_lm/modeling_prefix_lm.py) in several ways.

| Difference | Consequence for the argument |
|---|---|
| Group RMSNorm in ShellElastic, cumulative RMSNorm in their StairFormer trunk, full terminal RMSNorm in both. We use cumulative mean-subtracting LayerNorm throughout. | Same group dependencies as StairFormer in the trunk. Activation moments and the terminal representation can differ. Check A1. |
| They use RoPE, Q/K normalization and gated attention. We use learned positions and ordinary causal attention with fixed 64-channel heads. | Head size stays fixed as width grows. Fan-in counting survives. Attention scores, value mixing and gradients can have different scales. |
| They use bias-free SwiGLU. We use GELU, biases and fourfold expansion. | The down projection calculation above still works given A1. Biases are additive terms outside the proof. In a hidden-only test, keep them on the baseline rule and apply $1/4$ before adding bias. |
| They use AdamW epsilon $10^{-14}$ and no decay on norm gains. We use $10^{-8}$ before depth scaling and decay the norms and biases. | Small gradients may violate A4. The learning rate and decay product only describes the groups to which the rule is applied. |
| Their transfer analysis fixes depth. Our independent depths are 3, 6, 9 and 12. | Check each width comparison at a fixed depth. Our optional CompleteP multiplier $3/D$ on branches and block epsilon is constant within such a comparison. The proof gives no guarantee of combined depth and width transfer. |

## The tied classifier is a direct mismatch

[Table 1](https://arxiv.org/pdf/2610.15124#page=4) gives token embeddings the base $(\sigma_0,\eta_0,\lambda_0)$ and the sole output matrix $(\sigma_0/\sqrt{q_k},\eta_0/q_k,\lambda_0 q_k)$. Our `lm_head.weight` and token embedding are the **same parameter**. For $q_k\ne1$ the two prescriptions conflict. The output gradient also mixes with the input lookup gradient. Their [standalone config](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/scale1/standalone_d384.yaml) fixes the logit multiplier at one, matching our unit multiplier. For tokens seen in the context, the classifier row can already be correlated with the hidden state at initialization.

There is a simpler counterexample even for a token $v$ absent from the input. Its row $E_v$ is then independent of the initial hidden state $h$, so the current Gaussian initialization gives

$$
\mathrm{Var}(E_v^\top h\mid h) = \sigma_0^2 \lVert h\rVert^2
= \sigma_0^2\,64k\,\mathrm{RMS}(h)^2.
$$

At fixed hidden RMS this gives logit RMS proportional to $\sqrt{k}$. Hidden projection scaling alone leaves this factor intact. Multiplying logits by $1/\sqrt{q_k}$ would fix the initial scale for absent tokens, while the adaptive update requires a different power of $q_k$ under A3–A4.

For a closer implementation use one untied classifier per independent model with $q_k=64k/d_0$. [The authors' code disables the split when only the largest width is trained](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/elastic/models/shell.py#L394-L421). Untying adds $50{,}257\times64k$ trainable entries, or **38,597,376** at width 768. A fair comparison would need a matched untied baseline.

## Numerical check on individual models

[The CPU diagnostic](check_individual_mu.py) starts a separate three-layer pre-LN model for each of 1, 6 and 12 heads, each seed (42, 43, 44) and each rule. It uses the first 1,024-token FineWeb-Edu training sequence from that seed's stream, one next-token CE over 1,023 targets and the full 50,257-token vocabulary. For seed 42 the unmodified initial weights reproduced the saved hashes at six and twelve heads.

The hidden-only variant takes $d_0=64$ for illustration, keeps the Gaussian draws and $\sigma_0=0.02$, and applies the hidden projection table. Both variants keep the tied classifier, positions, norms and biases. Numbers pool squared values before taking the square root across seeds and, for projections, the three layers.

| Independent model | Final hidden RMS, current | Final hidden RMS, hidden scaling | Absent-token logit RMS, current | Absent-token logit RMS, hidden scaling | Predicted logit RMS, hidden scaling |
|---:|---:|---:|---:|---:|---:|
| 64 channels | 0.998 | 0.996 | 0.160 | 0.159 | 0.159 |
| 384 channels | 1.355 | 0.997 | 0.531 | 0.391 | 0.391 |
| 768 channels | 1.519 | 0.997 | 0.837 | 0.551 | 0.552 |

The logit check uses the first 1,024 vocabulary IDs absent from each input. The classifier still exhibits the predicted width dependence even when the final hidden RMS is nearly constant.

The next table compares **output blocks 1 and 12 inside one 768-channel model**. Each pair is ordered first block / last block. Both blocks receive gradients from the same single loss at width 12.

| Projection | Initial RMS, current | Initial RMS, hidden scaling | Direct change per unit LR, current | Direct change per unit base LR, hidden scaling |
|---|---:|---:|---:|---:|
| QKV | 0.160 / 0.738 | 0.159 / 0.159 | 10.49 / 175.35 | 9.87 / 5.57 |
| Attention output | 0.00450 / 0.09208 | 0.00420 / 0.00427 | 1.14 / 78.70 | 1.02 / 1.05 |
| FFN up | 0.159 / 0.750 | 0.159 / 0.160 | 10.38 / 205.61 | 9.87 / 5.29 |
| FFN down | 0.0259 / 0.3410 | 0.0130 / 0.0131 | 3.35 / 205.46 | 0.82 / 0.50 |

The direct change is computed analytically at step one from the clipped gradient $G$ as $\mathrm{RMS}(aX[G/(|G|+\epsilon)]^\top/q_r)$, with $q_r=a=1$ for the baseline. This isolates the adaptive term, excluding decay, bias changes and upstream changes. The scaled QKV update still varies by about 1.8× between blocks. The paper's order estimates allow finite differences like this.

This FP32 check uses one sequence per seed and runs no optimizer step. Actual training accumulates 256 sequences and uses BF16 autocast. The check establishes neither LR transfer nor a validation improvement. The [earlier synthetic check](check_mu_elastic.py) separately verified the row-wise AdamW algebra on packed views. Its split-head check concerns future multi-width experiments only.

```bash
python -m experiments.prefix_lm.check_individual_mu \
  --data ../yoco-flame/datasets/fineweb_edu_50b_gpt2 --seeds 42 43 44 \
  > individual_mu.tsv
```

## Decision for the 48-model study

Keep the current initialization, tied head and one common peak rate across the grid. Existing [width sweeps](WIDTH_TRANSFER.md) calibrate only that recipe. If testing width scaling separately, first tune the base hyperparameters on an independent small proxy with the candidate rules. Compare the baseline and hidden-only variant from scratch at fixed depth 3, separately at 1, 6 and 12 heads, with matched seeds, data and budgets. Check validation CE, clipping and throughput before considering any change to all 48 shapes. Keep the same recipe for every model in a reported comparison.
