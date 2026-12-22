# How we selected the recipe for 48 independent Prefix-LMs

**Scope.** This grid measures a common-LR recipe with documented precision exceptions. It does not estimate each width's best achievable loss. The [trial inventory](width_tuning/previous_runs.tsv) lists the blind spots for each stored experiment. The [new protocol](width_tuning/README.md) separates per-width LR selection, row initialization and depth transfer.

**One peak LR of 0.0037, additive pre-LN, and the depth terms of CompleteP with base depth 3.** We tuned the LR primarily on 384 channels. We used a common rate across widths to compare architectures. The experiments leave the best rate for most individual shapes unknown.

[48-row table with settings, parameter counts and validation results](individual_hyperparameters.tsv) · [Original run manifest and FLOPs](individual_models.tsv) · [Width-64 failures and recovery](WIDTH64_RECOVERY.md)

This is a snapshot from **22 December 2026 at 09:50 Dubai time**. We checked the 42 launched shapes against the saved training settings and model configs. The remaining six rows show the queued settings. At 2.5B, 33 finished without a confirmed collapse, one diverged, eight were running and six were planned. Four had also completed 5B. Empty scores mean the endpoint was unavailable. The table retains the 12-layer failure for audit. Exclude it from quality comparisons.

## 1. What we tuned

Widths below are hidden channels. A model of width 384 uses six 64-channel heads. Counts refer to distinct training trajectories, including seed repeats. A second cooldown from the same trajectory gives another endpoint.

| Inputs per run | Hidden × layers | Comparison | Seeds | Runs |
|---|---|---|---|---:|
| 100M | 384 × 3 | Pre-LN, 12 peak LRs | 42 | 12 |
| 100M | 384 × 3 | Block6 and full attention residuals, four rates each | 42 | 8 |
| 100M | 384 × 6 | Ordinary pre-LN and CompleteP, 0.0024 and 0.0034 | 42 | 4 |
| 300M | 384 × 3 | Pre-LN, 0.0037 and 0.0041 | 43, 44 | 4 |
| 1B | 384 × 3 | Pre-LN, both finalists | 43, 44 | 4 |
| 1B | 384 × 6 | Ordinary pre-LN and CompleteP, both finalists | 43, 44 | 8 |
| 1B | 64 × 3 and 768 × 3 | Both finalists at the two width extremes | 43, 44 | 8 |
| 100M | 768 × 3 with all 12 widths supervised | Both finalists with membership normalization on and off, separate study | 42 | 4 |
| 2.5B and 5B | 384 × 3 and 768 × 3 | Both finalists to check the common LR | 42 | 4 |
| 2.5B and 5B | 384 × 12 | Ordinary pre-LN and CompleteP, both finalists | 42 | 4 |

The [40 original trials](depth_tuning.tsv) are the first six rows. The [1B width table](width_transfer.tsv) reuses the four 384 × 3 trials. The [shared-width screen](shared_widths.tsv) was separate from the static grid. Three of the eight [long calibration runs](INDIVIDUAL.md#selected-recipe-and-calibration-results) also count in the grid. The two later 64 × 3 restarts tested a failure after the grid began.

We initially tested 0.0003, 0.0006, 0.0012, 0.0017, 0.0024, 0.0034, 0.0048 and 0.0068. We manually added 0.0028, 0.0031, 0.0037 and 0.0041 around the strongest region. The AttnRes rates were 0.0024, 0.0034, 0.0037 and 0.0041. The main selection criterion was validation cross-entropy (CE) in nats per target. Lower is better.

### Why 0.0037

| Three-layer shape | Inputs | CE at 0.0037 | CE at 0.0041 | Lower CE |
|---|---:|---:|---:|---:|
| 64 | 1B | 5.12778 | 5.14094 | 0.0037, split seeds |
| 384 | 1B | 4.01332 | 4.00626 | 0.0041, split seeds |
| 768 | 1B | 3.79249 | 3.80004 | 0.0037, both seeds |
| 384 | 2.5B | 3.91173 | 3.91078 | 0.0041 |
| 768 | 2.5B | 3.66917 | 3.67186 | 0.0037 |

The 1B scores average seeds 43 and 44 on the confirmation subset. The 2.5B scores use seed 42 and full validation. Compare rates within each row. We retained 0.0037 unless 0.0041 improved both 2.5B three-layer controls. That rule was an experiment design choice. Width 64 had only the two-rate, two-seed 1B check before the grid.

## 2. Hyperparameter transfer

For each physical depth D, the [pre-LN block](../../custom_models/prefix_lm/layers.py) computes

$$
s=3/D,\qquad u=x+s\,\mathrm{Attention}(\mathrm{LN}_1(x)),\qquad
y=u+s\,\mathrm{MLP}(\mathrm{LN}_2(u)).
$$

The [optimizer](../../custom_models/prefix_lm/modeling_prefix_lm.py) uses the same multiplier on AdamW epsilon for all block parameters, including their norm parameters and biases. Token embeddings, the tied classifier, position embeddings and the final norm keep epsilon 1e-8. LayerNorm's own epsilon stays 1e-5 throughout. These are the **depth terms** of [CompleteP, Table 1](https://arxiv.org/pdf/2505.01618#page=4) with alpha 1. We used the following values across every width.

| Layers | Trainer option | Attention and MLP scale | Block AdamW epsilon | Peak LR |
|---:|---|---:|---:|---:|
| 3 | `add` | 1 | 1e-8 | 0.0037 |
| 6 | `completep` | 1/2 | 5e-9 | 0.0037 |
| 9 | `completep` | 1/3 | 3.333333e-9 | 0.0037 |
| 12 | `completep` | 1/4 | 2.5e-9 | 0.0037 |

Every shape starts from fresh weights and optimizer state. Across widths, the LR, initialization standard deviation and decay stay constant. We ran no width-dependent μP or [μ-Elastic](MU_ELASTIC.md) scaling. Nine layers received the transferred depth settings without a separate sweep.

**Evidence is mixed.** At 384 × 12, seed 42 and LR 0.0037, CompleteP improved CE from 3.72597 to 3.68900 at 2.5B and from 3.64740 to 3.63408 at 5B. At LR 0.0041 ordinary pre-LN won at 5B, 3.61556 versus 3.61835. At 384 × 6 and 1B, CompleteP improved mean CE at 0.0041 and slightly worsened it at 0.0037. The grid started before wider paired depth checks or additional long-run seeds.

## 3. Final model and optimizer settings

Each cell below is one physical model. Values are **millions of trainable parameters** with tied embeddings counted once. Every projection has block-lower-triangular connectivity. Each model supervises its own final width and layer with next-token CE. The 48 models have separate weights. Attention residuals, hierarchical self-distillation and membership-normalized gradients were all off.

| Hidden | Heads | FFN | 3 layers | 6 layers | 9 layers | 12 layers |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 256 | 3.432 | 3.582 | 3.732 | 3.882 |
| 128 | 2 | 512 | 7.012 | 7.459 | 7.906 | 8.354 |
| 192 | 3 | 768 | 10.739 | 11.631 | 12.523 | 13.415 |
| 256 | 4 | 1024 | 14.613 | 16.098 | 17.582 | 19.067 |
| 320 | 5 | 1280 | 18.635 | 20.859 | 23.084 | 25.308 |
| 384 | 6 | 1536 | 22.804 | 25.916 | 29.027 | 32.139 |
| 448 | 7 | 1792 | 27.121 | 31.267 | 35.414 | 39.560 |
| 512 | 8 | 2048 | 31.585 | 36.914 | 42.242 | 47.570 |
| 576 | 9 | 2304 | 36.197 | 42.855 | 49.513 | 56.171 |
| 640 | 10 | 2560 | 40.956 | 49.091 | 57.226 | 65.361 |
| 704 | 11 | 2816 | 45.863 | 55.622 | 65.382 | 75.141 |
| 768 | 12 | 3072 | 50.917 | 62.448 | 73.980 | 85.511 |

| Setting | Value used by the [individual trainer](tune_depth.py) |
|---|---|
| Architecture | Hierarchical LayerNorm, causal attention, learned absolute positions, biased projections, GELU, zero dropout |
| Initialization | Normal weights with standard deviation 0.02, zero biases and unit LayerNorm gains |
| Optimizer | AdamW, betas 0.9 and 0.95, weight decay 0.1, global norm clipping at 1.0, seed 42 |
| Data | Packed FineWeb-Edu with GPT-2 tokenizer, 50,257 tokens in the vocabulary |
| Per update | 256 sequences × 1,024 inputs = 262,144 inputs and 261,888 shifted targets. One GPU accumulates 64 microbatches of four sequences |
| Precision | FP32 parameters and BF16 autocast. Only the selected 64 × 3 model uses FP32 pre-LN attention including both projections |
| Schedule | 500 warmup steps, flat peak LR, final 10% linear decay to zero |
| Budgets | 9,537 updates at 2.5B and 19,073 at 5B. The longer run restores the state at update 8,583 before the first cooldown |
| Validation | Same 33,521,664 next-token targets for every long-run endpoint |

## 4. Divergence

**Later audit on 22 December.** The [kernel and gradient report](NUMERICAL_AUDIT.md) confirms attention backward error in the two failed runs. The 320 × 6 endpoint subsequently finished at CE 4.31331. Four wider models also showed large local attention errors on two samples. The audit leaves the original experiment rows and training settings unchanged.

The original BF16 64 × 3 and 64 × 12 runs both collapsed. Their completed validation CE values were 9.15044 and 7.66299. The 64 × 3 replacement uses FP32 attention with the original LR. The 64 × 12 result remains a failure. The 64 × 6 and 64 × 9 entries still describe the planned BF16 recipe at this snapshot.

The [checkpoint analysis](WIDTH64_RECOVERY.md) documents how the query and key magnitudes grew, the effect of rounding, both restarts and the limits of the diagnosis. The 256 × 12 and 768 × 12 spikes subsided before cooldown. The 320 × 6 run had rising loss and elevated gradients at the snapshot and needs its endpoint checked.
