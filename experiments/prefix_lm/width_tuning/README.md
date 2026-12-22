# Width-specific LR tuning for the independent Prefix-LMs

**Current E0 plan.** Start at [64 channels and six layers](E0.md) with one seed, RoPE and the staged 21 + 12 + 0–2 search. Use the [GPU pool](run_w64_pool.sh) for one trial per visible GPU or the [depth-6 script](run_w64_d6.sh) for one GPU. Both preview the grid by default. The sections below preserve earlier research and alternatives.

**Earlier proposals.** The [three-layer reference for depth tuning](DEPTH_LR.md), [width-128 proxy budget](TRANSFER_BUDGET.md) and 300M-token screen below describe separate alternatives.

**22 December 2026 · Research and proposed experiments.** The current 48-model grid is a common-rate comparison. It cannot identify the best LR for each width. Preserve its results and label the precision exceptions. Run a separate per-width comparison with one frozen attention implementation. No new training is included in this report.

**Earlier proposal.** Compare the existing recipe, row-wise initialization alone, and the hidden-layer rules from μ-Elastic on matched models before adopting a new parameterization. Tune the base LR at each physical width. The first two decisions address different problems. A global LR cannot change the relative scales of different rows within the same projection. Scaling rows alone cannot establish the best LR or prevent attention backward errors.

[Historical trial notes](previous_runs.tsv) · [108 initialization checks](initialization.tsv) · [Proposed pilot](pilot.tsv) · [Proposed per-width screen](width_screen.tsv) · [Attention audit](../NUMERICAL_AUDIT.md)

## 1. What fan-in means here

Let $K$ be the number of active head blocks, $b=64$ the fixed head size, and $r=1,\ldots,K$ a one-based **output block row**. Total hidden width is $Kb$. In a square projection the row is $[W_{r1}\;\ldots\;W_{rr}]$, a $b\times rb$ matrix in PyTorch's output-by-input convention. It contains $r$ live tiles. Every output neuron in this row sees **all** $rb$ inputs. One fan-in scale applies to the entire row. Using each tile's local fan-in of 64 would miss the contribution of the other tiles.

| Projection | Row shape | Fan-in for row $r$ |
|---|---:|---:|
| Fused QKV | $192\times64r$ | $64r$ |
| Attention output | $64\times64r$ | $64r$ |
| FFN up | $256\times64r$ | $64r$ |
| FFN down | $64\times256r$ | $256r$ |

For example, row 6 of QKV is $192\times384$ even inside a 768-channel model. The same row in a 384-channel model has exactly the same shape. The two independently trained models learn different weights. In the [packed parameter](../../../custom_models/prefix_lm/layers.py), take rows `r*(r-1)//2:r*(r+1)//2` and view them as one matrix. A generic fan-in calculation on the two-dimensional packed storage would incorrectly use the storage stride.

Given independent, centered weights, $\mathrm{Var}(w^\top x\mid x)=\sigma^2\lVert x\rVert^2$. At comparable input RMS, holding output RMS fixed requires $\sigma\propto 1/\sqrt{\mathrm{fan\_in}}$. A constant of proportionality still has to be chosen, separately for each type of projection if necessary.

### Why the first row used 0.02

We chose 0.02 to preserve the old one-head model exactly while isolating the effect of varying fan-in. It was the value of `initializer_range` in our GPT-2 config. The Prefix-LM paper gives no such GPT-2 optimum. The 64-channel block defines the unit of width. It does not determine the initialization gain.

For unit RMS input and row fan-in $64r$, using $s/\sqrt r$ gives an initial output RMS near $8s$. At $s=0.02$ the target is 0.16. Choosing 0.02 at the **384-channel row** instead would give $s=0.02\sqrt 6\approx0.0490$. Those are different experiments. The FFN down row has fan-in $256r$ and receives GELU activations. Holding that projection's first row fixed is a control, without any claim of equal scale across projection types.

I tested three starting scales at depths of three layers, using widths 64, 384 and 768 and seeds 42–44. The [27 measurements](first_row_scale.tsv) use the trainer's initialization code, FP32, one 1,024-token input per seed and no optimizer steps. Each setting retains the same tied embeddings, positions and underlying random draws. RMS values pool layers and seeds.

| First-row std | QKV RMS at 64 | QKV RMS at 768, first / last row | FFN down RMS at 64 |
|---:|---:|---:|---:|
| 0.01 | 0.079 | 0.080 / 0.080 | 0.0064 |
| 0.02 | 0.159 | 0.160 / 0.159 | 0.0261 |
| 0.04 | 0.319 | 0.319 / 0.319 | 0.1094 |

All three scales balance initial QKV magnitudes across rows. The FFN response changes much more. To select $s$, compare all three at matched LRs and seeds on these widths before extrapolating. Retain the uniform 0.02 control. At width 64 reuse its results for $s=0.02$. The [individual trainer](../tune_depth.py) accepts `--row-init-std 0.01`, `0.02` or `0.04`. Omitting the flag preserves the original uniform scheme. This changes hidden projections at initialization only, with no AdamW row scaling or embedding change.

### What the papers and releases establish

* **Prefix-LM.** [Section 3.1](https://arxiv.org/pdf/2611.41819#page=4) specifies the dependency mask and prefix statistics. [Appendix C.5.2](https://arxiv.org/pdf/2611.41819#page=21) keeps the triangular structure in independent training. I found no GPT-2 row-wise initialization formula, initialization std or width-transfer rule in the paper. The Gaussian std 0.12 in [Appendix C.3](https://arxiv.org/pdf/2611.41819#page=20) belongs to synthetic low-rank regression. The uniform std 0.02 is [our implementation choice](../../../custom_models/prefix_lm/modeling_prefix_lm.py).
* **StairFormer (Fully Nested Transformers).** The [workshop paper, Appendix B.1](https://openreview.net/pdf?id=yv7Ie3UzlA#page=10) documents a Muon/AdamW split. [Appendix D](https://openreview.net/attachment?id=yv7Ie3UzlA&name=pdf#page=14) discusses block-row Muon. The explicit initialization comes from the authors' released [row layout](https://github.com/SprocketLab/fully-nested-transformers/blob/38b8cd76d35cbcc0bbd1436266fd9109c7ad2337/nanochat/gpt_nested.py#L259-L276) and [initialization code](https://github.com/SprocketLab/fully-nested-transformers/blob/38b8cd76d35cbcc0bbd1436266fd9109c7ad2337/nanochat/gpt_nested.py#L728-L782). A row with cumulative input dimension $n$ draws Q, K and V uniformly on $[-\sqrt{3/n},\sqrt{3/n}]$ (std $1/\sqrt n$). MLP up has std $0.4/\sqrt n$. Attention output and MLP down start at zero. Token and output matrices are separate, with std 0.8 and 0.001. They also [normalize Q and K](https://github.com/SprocketLab/fully-nested-transformers/blob/38b8cd76d35cbcc0bbd1436266fd9109c7ad2337/nanochat/gpt_nested.py#L554-L583). Their first QKV row at $n=64$ would have std 0.125, 6.25 times ours. Importing their absolute constants would change multiple variables.
* **ShellElastic.** The authors' [Appendix C.5](https://arxiv.org/pdf/2610.15124#page=25) explicitly extends the argument to equal-width StairFormer groups. They apply their own parameterization to that architecture. The [released StairFormer baseline](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/stairformer/stairformer.yaml) uses five groups of width 208. Its settings differ from Trost's original implementation.

## 2. Which parts of μ-Elastic transfer?

The [ShellElastic paper](https://arxiv.org/pdf/2610.15124#page=4) and [optimizer specification](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/elastic/models/shell.py#L643-L675) use $q_r=64r/d_0$ with a fixed proxy width $d_0$. For our single-exit training the corresponding structure is `supported=[1,...,K]`, `trained=[K]`. Setting `supported=[K]` would make the trunk dense. [The authors disable the split readout for a single trained maximum width](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/elastic/models/shell.py#L394-L410).

For $y=aWx+b$ and FFN expansion $e=4$, the hidden part of Table 1 specializes to the following nominal rules.

| Row | Weight std | Forward multiplier $a$ on $Wx$ | AdamW LR | Weight decay |
|---|---:|---:|---:|---:|
| QKV, attention output, FFN up | $\sigma_0/\sqrt{q_r}$ | 1 | $\eta_0/q_r$ | $\lambda_0q_r$ |
| FFN down | $2\sigma_0/\sqrt{q_r}$ | 1/4 | $\eta_0/q_r$ | $\lambda_0q_r$ |

The down row reads four times as many coordinates. Its effective initial std after the multiplier is $\sigma_0/(2\sqrt{q_r})$. Multiplying the bias by 1/4 would change a separate parameter. The LR and decay factors preserve the relative shrinkage per step. Multiplying raw gradients by $1/q_r$ alone generally cancels in Adam's moment normalization. Apply LR and decay at the optimizer update. The [packed-view diagnostic](../check_mu_elastic.py) checks this algebra.

| Claim | Verdict for our setup |
|---|---|
| Prefix preservation | **Yes.** The same row always sees the same input prefix. Cumulative LayerNorm and GELU preserve this dependency. Different scale constants per row preserve it too. |
| Initialization and one direct update | **Conditional.** Under [A1–A4 and Appendix C.2](https://arxiv.org/pdf/2610.15124#page=23), $a^2N\sigma^2$ is width-independent for $N$ live inputs. With aligned Adam updates, $aN\eta_0/q_r$ is also width-independent. The heuristic requires nonvanishing bounded input moments, independence at initialization, alignment with the batch gradient and nondegenerate Adam moments. Cumulative LayerNorm, clipping, finite epsilon, bias terms and saturated attention can affect those assumptions. |
| Joint loss argument | **Unneeded here.** Step 6 has one active term. All rows receive a path to one loss. A single term does not guarantee alignment after averaging over tokens. |
| Embedding and output | **Direct mismatch.** The paper assigns base LR and std to the embedding and width-scaled LR and std to the readout. Our tied tensor cannot receive both prescriptions when $q_K\ne1$. It is also correlated with hidden states for tokens in the context. The split for multiple output widths would not resolve input/output tying. |
| Optimal LR and stability | **Unestablished.** The theorem concerns direct one-step scaling at fixed depth. Our residual and hidden epsilon multiplier $3/D$ is a separate depth intervention. No theorem here guarantees transferable optima, stable BF16 attention, or the best validation loss at 2.5B or 5B. |

The [paper's proxy](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/proxy/standalone_d128.yaml) has width 128 and 32 layers. Our diagnostics use $d_0=64$, so $q_r=r$. Our proposed hidden-only comparison retains tied embeddings and baseline gains, biases, decay treatment and learned positions. It also retains Gaussian draws while the paper uses a truncated normal. Call this a **hidden-layer ablation**. A closer full comparison would require an untied classifier and an equally untied control, adding $50{,}257\times64K$ parameters to each. See the [earlier derivation and tied-logit counterexample](../MU_ELASTIC.md).

## 3. What we measured

[All 108 observations](initialization.tsv) cover 12 separate three-layer widths, three rules and seeds 42, 43 and 44. The [CPU diagnostic](../check_individual_mu.py) uses the first 1,024-token training sequence from each seed, FP32, the full tokenizer vocabulary, one loss and the clipped first gradient. The three conditions share the underlying draws and tokens within a width and seed.

* `uniform` is our existing Gaussian std 0.02 and one LR for all weights.
* `row_init` changes only hidden weight std to $0.02/\sqrt r$ for all four projections, anchoring **each projection type** at its own first row. FFN down still has fourfold fan-in and no extra forward multiplier. This isolates the row index. It is identical to `uniform` at 64 channels.
* `hidden` uses the coupled hidden-layer table above, with $\sigma_0=0.02$ and $d_0=64$. It changes the FFN down scaling even for one head.

| 768 × 3, pooled over layers and seeds | QKV RMS first / last | Direct QKV change per base LR first / last | Last / first change | Absent-token logit RMS |
|---|---:|---:|---:|---:|
| Uniform | 0.160 / 0.738 | 10.49 / 175.35 | 16.72 | 0.837 |
| Row initialization only | 0.160 / 0.159 | 10.51 / 70.84 | 6.74 | 0.552 |
| Coupled hidden rules | 0.159 / 0.159 | 9.87 / 5.57 | 0.56 | 0.551 |

Numbers are root means of squared per-layer RMS values. The last-row QKV RMS over the 12 widths ranged from 0.159 to 0.738 under the uniform rule and from 0.159 to 0.160 under row initialization. At width 384, last/first direct-change ratios were 6.24, 3.70 and 0.61 respectively. The coupled rule substantially reduces the disparity and reverses its direction in these measurements.

**Limits.** The change is the direct bias-corrected first Adam term per unit base LR with fixed activations, excluding decay and changes to biases and upstream layers. No optimizer step or training was performed. Real training accumulates 256 sequences per update with mixed precision. These numbers cannot rank trained loss or prove transfer. At width 64 the row-index-only change is exactly zero, so this mechanism cannot explain the single-head collapse by itself. The [matched restarts](../WIDTH64_RECOVERY.md) isolate LR and precision interventions separately. The [numerical audit](../NUMERICAL_AUDIT.md) documents attention amplification after collapse.

## 4. Evidence for choosing candidate LRs

| Source | Practice | Use here |
|---|---|---|
| [ShellElastic sweep definitions](https://github.com/jincan333/ShellElastic/blob/9ef0d599b1a0ead016a36e03834e184ebc5e8bc0/configs/paper/sweeps.yaml#L1-L20) | The LR values are 0.0001, 0.00033, 0.001, 0.002, 0.0033, 0.01 and 0.033. They sweep initialization and weight decay separately with other settings fixed. | Use a broad multiplicative range. Their optimum belongs to a different architecture and optimizer configuration. |
| [Prefix-LM Appendix C.3](https://arxiv.org/pdf/2611.41819#page=20) | Powers of two, three tuning seeds, expansion when a boundary wins, five additional evaluation seeds. This is the regression experiment. | Use a rule for edges and hold seeds back. |
| [μTransfer Appendix F](https://arxiv.org/pdf/2203.03466#page=31) | Searches discrete log-scaled LR candidates and other multipliers, including quarter-octaves on translation tasks and half-octaves in the BERT search. | Use geometric midpoints for refinement. |
| [On the Nonlinearity of Learning Rate Scaling for LLM Training, §3](https://arxiv.org/pdf/2606.29158#page=4) | Sweeps unit steps in log₂ LR at fixed model size and data budget. It tracks optimizer and loss trajectories and fits a curve. The embedding optimizer is separate. | Track trajectories and compare at common budgets. Select an observed rate to avoid extrapolating from a sparse grid. |

### Proposed experiment order

The [planner](plan.py) generates comparison rows for the original scale of 0.02. The three-scale sensitivity check above is a separate proposal with additional cost. The trainer supports uniform and row-wise initialization and an optional validation score on pause. Coupled μ-Elastic optimizer rules and independent confirmation splits still need integration. No LR sweep has been submitted.

1. **Freeze the backend and schedule.** The proposed speed-oriented run uses `--attention-backend flash_attn --cuda-graph`, BF16 projections and FP32 master parameters. Keep the same backend, deterministic setting, tokenizer, 262,144 inputs per update, AdamW (0.9, 0.95), base epsilon $10^{-8}$, base decay 0.1 and global clip 1.0. Only the declared hidden rule changes row decay. Fix residual scaling and block epsilon at $3/D$ times baseline. Use [the math and FP64 gradient checks](../FLASH_ATTENTION.md) as diagnostics at checkpoints and before promoting a spiking trial. Both BF16 Flash implementations showed large errors on the collapsed model. Keep runs using different kernels separate.
2. **Compare parameterizations first.** [Pilot](pilot.tsv) at widths 64, 384 and 768, depth 3, across the three rules, the same six rates and seeds 45/46. Reuse the 64-channel uniform control for `row_init`. The pilot has 96 distinct partial runs. Compare both matched-rate performance and the best observed rate for each rule. Give each rule the same search and confirmation budget. Keep one parameterization across widths in the primary study. If rankings conflict, report the interaction and keep the uniform recipe as reference. Do not infer that a difference between `row_init` and `hidden` is caused solely by LR, since the FFN down multiplier also changes.
3. **Screen all 12 widths independently at depth 3.** The [width manifest](width_screen.tsv) shows the uniform reference. Regenerate with `--rule row_init` or `--rule hidden` for the selected rule. Use the geometric grid $0.0024 \cdot 2^j$ with $j=-3,-2,-1,0,1$, giving **0.0003, 0.0006, 0.0012, 0.0024, 0.0048**. Include **0.0037** as a matched historical-rate control. The anchor comes from the successful lower-rate 64 × 3 run. No width is assumed to prefer that rate. Always use paired seeds and identical token order. Within a rule and seed, match initialization hashes. Between rules, verify the same underlying draws and the specified rescaling.
4. **Keep the real training horizon.** Schedule 9,537 updates, 500 warmup steps, and final 10% linear cooldown. Pause at 1,144 updates (299,892,736 inputs) on the plateau. Save weights, optimizer, scheduler, RNG and data position. Evaluate on development windows `[0,32768)` sampled every eighth row, as in the earlier screen. A separate short schedule would move the warmup and cooldown. Rank by mean validation CE across the paired seeds. Report both seeds. Missing runs leave the comparison pending. Retain and report numerical failures with their seed, last stable step and loss. A rate with a documented failed seed cannot win. Keep finite poor results in the table. Break exact ties toward the lower rate.
5. **Refine reproducibly.** An interior winner receives the geometric midpoint on each side using its actual neighbors, including the control. If 0.0024 wins, those are $\sqrt{0.0012\cdot0.0024}$ and $\sqrt{0.0024\cdot0.0037}$. A boundary winner triggers one factor-of-two expansion in that direction on both seeds. Re-rank and refine if bracketed. If still at the edge, mark it unbracketed and report that uncertainty. A documented upper failure bounds the search. Never extrapolate above it. Apply the same rule and budget to each width and variant.
6. **Confirm through the failure interval.** Continue both leading completed rates on both seeds through the full 2.5B endpoint. Log the 1B milestone and the plateau between updates 3,815 and 8,583. Save checkpoints every 256 updates and increase resolution around spikes. Record train and validation CE, pre-clip norm, fraction clipped, per-head Q/K RMS, score extrema, per-row update RMS and attention backward errors on fixed windows. Evaluate the two candidates on contiguous validation windows `[32768,65536)`. Re-rank by paired mean CE, report differences per seed and any ranking reversal. A seed disagreement is uncertainty, even when a mean winner exists. Recheck the precision of high-error runs before interpreting shape comparisons.
7. **Test transfer and report.** For depths 6, 9 and 12 at each width, test the transferred rate and rates divided and multiplied by $\sqrt2$ under the same depth rule. Expand if a neighbor wins. Report separate tables for a shared rate within each width and for independently optimized depths. A depth-3 winner only establishes a depth-3 ranking. After freezing decisions, use new seeds 47–49 and reserved validation windows `[65536,94208)` for reporting. Audit prior use and data overlap before calling these windows held out. Run matched controls on those seeds for any improvement claim. Report raw seed scores and range. Validation-window resampling cannot substitute for training seeds. Treat 5B as a separate horizon and branch before the 2.5B cooldown.

**Compute implications.** The pilot screen costs 28.79B aggregate inputs. The one-rule 12-width screen costs 43.18B (144 partial runs), two interior refinements per width cost 14.39B, and continuing two rates per width on both seeds costs a further 105.61B. Together the one-rule stages cost 163.19B inputs before extensions, fresh evaluation seeds or deeper checks. Reuse matching pilot trajectories. These counts exclude extra pilot refinements and confirmations for discarded parameterizations. No compute is reserved by this plan.

### Example of one screening run

This command starts training. It pauses after 1,144 updates on the full schedule and writes `screen-1144.json` and `resume.pt`. For the original uniform initialization omit `--row-init-std`. To continue a selected candidate, keep its settings and output directory, replace `--pause-after 1144 --score-on-pause` with `--resume`, and separately evaluate the reserved confirmation windows. A short timing run cannot choose a rate.

```bash
python -m experiments.prefix_lm.tune_depth --individual --width 6 --depth 3 --residual add \
  --data "$DATA" --output exp/width-study/row002-w384-lr0024-s45 \
  --attention-backend flash_attn --cuda-graph --seed 45 --lr 0.0024 --row-init-std 0.02 \
  --steps 9537 --pause-after 1144 --score-on-pause
```

## 5. Limits of the earlier runs

The [trial inventory](previous_runs.tsv) was generated at 10:58 Dubai time on 22 December 2026. It records 119 physical trial directories, counting separate horizons and excluding symlink duplicates. It includes 105 other endpoints, two documented collapses, four interrupted attempts and eight records without an endpoint at capture. These counts describe files, not distinct models or independent replicates. Every saved config in the inventory uses std 0.02 and a tied head. Blank attention columns mean no matched sample in the audit. The recorded ratios are forced BF16 Flash replays, including the selected FP32-attention control, and do not classify training success.

| Earlier comparison | What it established | What it did not test |
|---|---|---|
| 384-channel 100M screen | A local candidate region for the tested optimizer and residual variants | The eight initial rates and four manual refinements did not define a reproducible edge rule. One seed, 20-step warmup, no other widths or row rules. |
| 300M and 1B confirmations | Compared 0.0037 and 0.0041 on seeds 43 and 44. At 1B the three-layer width checks covered 64, 384 and 768. | No interior widths beyond 384, no wide bracket at 64 or 768, no AdamW row groups. At 1B warmup was 200 steps and cooldown finished by step 3,815. The original collapse became evident at 4,320. |
| 12 shared widths at 100M | Compared two LRs with membership normalization on and off | One jointly trained model per arm cannot establish an LR optimum for independently trained shapes. |
| 2.5B/5B calibration | Compared two rates for 384 × 3 and 768 × 3, and two depth rules for 384 × 12 at those rates | Single seed. The 5B trajectories share pre-cooldown history with 2.5B. No global width-transfer test. |
| 48-shape grid | Describes quality under a transferred common LR and the depth multiplier | No dedicated LR sweep for every width, initialization sweep, μP or μ-Elastic parameterization. The 64 × 3 replacement changes attention precision. Finite CE can conceal an inaccurate backward pass. |
| Width-64 restarts | Same initial weights and data, with one change at a time relative to the failed 64 × 3 control | The 0.0024 plus FP32 combination is missing. No initialization comparison, additional seed, general depth guarantee or proof of the first trigger. |

For every future comparison, record the intended claim, model and optimizer rule, changed variables, fixed variables, exclusions, data and initialization fingerprints, seed, backend, step schedule, checkpoints, failure criteria, all attempted candidates and the reason for promoting a winner. Keep early screens, full-horizon confirmations and untouched evaluation results distinct. Tag any post-hoc change before using it in a comparison.

### Reproduce the research checks

From the repository root in the project Python environment, set `DATA` to the packed FineWeb-Edu GPT-2 corpus. The following commands read the corpus or saved metadata and print diagnostics or plans. They launch no training.

```bash
python -m experiments.prefix_lm.check_individual_mu --data "$DATA" --widths 1 2 3 4 5 6 7 8 9 10 11 12 --seeds 42 43 44 --rules uniform row_init hidden --summary
python -m experiments.prefix_lm.check_individual_mu --data "$DATA" --rules row_init --row-init-std 0.01 0.02 0.04 --summary
python -m experiments.prefix_lm.check_mu_elastic
python -m experiments.prefix_lm.width_tuning.trial_notes exp/prefix_lm
python -m experiments.prefix_lm.width_tuning.plan --pilot
python -m experiments.prefix_lm.width_tuning.plan --rule uniform
python -m pytest -q tests/test_prefix_lm_width_tuning.py
```

The inventory reads the live experiment directory and can grow as jobs finish. The supplied tables describe the snapshot above.
