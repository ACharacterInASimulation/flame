# Width 64, 12 layers · Proposed independent Prefix-LM sweep

**Historical proposal.** The [current E0 search](E0.md) starts at six layers, uses one seed and applies RoPE.

[Proposed LR and weight decay grid](proxy64_d12_lr.tsv) · [CPU initialization measurements](proxy64_d12_init.tsv) · [Historical trials](previous_runs.tsv)

Only the initialization checks have run for this design. The 12-layer model is the reference for the width study. At 64 channels the single block has $q_1=1$. A second width is required to test width transfer. Keep the earlier three-layer results separate.

## Grid

For peak LR and hidden initialization standard deviation use half-steps in log₂ space. Adjacent candidates differ by a factor of $\sqrt{2}$. Use the full-precision values from the formulas.

| Quantity | Formula | Candidates, rounded |
|---|---|---|
| Peak LR $\eta$ | $10^{-3} 2^{j/2}$, $j=-3,\ldots,3$ | 0.00035355, 0.0005, 0.00070711, **0.001**, 0.00141421, 0.002, 0.00282843 |
| Hidden init std $\sigma$ | $0.02\,2^{k/2}$, $k=-2,\ldots,2$ | 0.010000, 0.014142, **0.020000**, 0.028284, 0.040000 |
| AdamW decay $\lambda$ | $10^{-2+i/2}$, $i=0,1,2$ | 0.01, **0.03162278**, 0.1 |

The center values set the search range. None has been shown optimal for this model. The LR and initialization grids follow the requested spacing. [μTransfer Appendix F](https://arxiv.org/pdf/2203.03466#page=32) also used half-steps in log₂ LR for a BERT proxy. For weight decay, 0.01 and 0.1 span a factor of ten, which cannot be covered exactly by an integer number of half-steps in log₂. I propose one geometric midpoint, giving two equal half-steps in log₁₀.

**Evidence for the decay range.** [ShellElastic, Table 9](https://arxiv.org/pdf/2610.15124#page=29) used 0.01 and our earlier runs used 0.1. [Appendix H](https://arxiv.org/pdf/2610.15124#page=44) reports a broad flat region in the authors' own setting. They used separate sweeps in [Figure 3](https://arxiv.org/pdf/2610.15124#page=9). We propose crossing LR and decay to check their interaction, as in [Stanford CS312, Assignment 2, Problem 2](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf#page=6). The specific values and selection stages here are our design.

**Interaction.** AdamW multiplies the existing parameter by $1-\eta_t\lambda$ before adding the adaptive update. Over the actual schedule with 8,811 peak-equivalent steps, the decay-only fraction $\prod_t(1-\eta_t\lambda)$ at peak LR 0.001 is 0.916, 0.757 or 0.414 for the three decay values. This describes only the contribution of the initial weight. Varying LR at fixed decay also changes this product.

## Order and cost

Train every selected setting from scratch with the same two seeds, 45 and 46. Match data order and initial random draws across candidates for each seed. Use the same development windows after full cooldown.

| Stage | Selection rule | New settings | New runs | Estimated A100-hours |
|---|---|---:|---:|---:|
| A | Cross all 7 LRs with all 3 decays at $\sigma=0.02$ | 21 | 42 | 139.2 |
| B | Keep the best decay from A. At its winning LR and the two neighboring rates, try the other 4 initialization values. Reuse the center initialization from A. | 12 | 24 | 79.5 |
| C | If B selects a different initialization, check the other 2 decays at the winning LR and initialization. | 2 | 4 | 13.3 |
| **Staged maximum within the grid** | **One third of the full grid** | **35** | **70** | **232.0** |
| Full Cartesian comparison | $7\times 3\times 5$ | 105 | 210 | 695.9 |

With a 20% planning margin, budget about 167 A100-hours for A and 279 for all three stages. The [historical 3.314 A100-hours per run](transfer_hours.tsv) includes validation with a different attention backend and parameterization. Re-estimate from A. The totals exclude range extensions, retries, fresh confirmation seeds and wider models. This search can miss combinations where changing initialization moves the best LR outside the three-rate window or changes the preferred decay elsewhere.

**Selection and boundaries.** Report paired per-seed loss differences and rank by mean development cross-entropy, requiring both seeds to finish without collapse. Inspect pre-clip norms, clipping frequency, Q/K growth and late loss spikes. Audit suspicious attention gradients against a high-precision reference. Record failures separately. For an interior winner use one LR on either side. If a neighbor collapsed at the same decay, use the next closest stable rate and flag the asymmetric search. With fewer than three stable rates use only the stable ones. If the optimum appears unbounded at an edge, report the direction and separately price an extension before claiming a minimum. Confirm close or conflicting rankings using a fresh seed.

## Recipe and scope

- One independent 64-channel, one-head, 12-layer additive Pre-LN model. One supervised exit. Residual scale 1. Tied vocabulary weights and learned position weights start at standard deviation 0.02 in all runs.
- Test the hidden projection rules from [ShellElastic Table 1](https://arxiv.org/pdf/2610.15124#page=4) with the local Gaussian draws. QKV, attention output and FFN up start at $\sigma$. With expansion four, the FFN down weight starts at $2\sigma$ and its linear term is $Wx/4+b$. This factor applies only to the down projection. Keep unit norm gains, zero biases and the existing optimizer's decay coverage. This is a hidden-layer adaptation. The tied head and decay on norm gains differ from the paper.
- Use the same deterministic BF16 external FlashAttention backend across candidates with FP32 master weights. Keep AdamW betas (0.9, 0.95), epsilon $10^{-8}$ and global gradient clipping at 1. FineWeb-Edu with GPT-2 tokenization and 1,024-token rows. Each run has 9,537 updates of 262,144 input tokens, including 500 warmup steps and a final 954-step linear cooldown. Select on a fixed development set and reserve separate data for confirmation.
- [The current trainer](../tune_depth.py) needs the FFN down rule and explicit per-trial decay configuration for this plan. The row initialization flag alone cannot implement the rule. The TSV is a planning table.

## Initialization check

CPU FP32, seeds 42–44, one 1,024-token FineWeb-Edu training row per seed. The same draws were rescaled for each hidden standard deviation with the FFN rule above. The embedding plus position input RMS was 0.0282. Each value below is the root mean square pooled over seeds and, for QKV and FFN, all twelve layers. No training or optimizer steps on the models were performed.

| Hidden standard deviation | QKV RMS | FFN output RMS | Residual RMS before final norm |
|---:|---:|---:|---:|
| 0.010000 | 0.0795 | 0.00320 | 0.0302 |
| 0.014142 | 0.1125 | 0.00645 | 0.0364 |
| 0.020000 | 0.1594 | 0.01303 | 0.0624 |
| 0.028284 | 0.2256 | 0.02659 | 0.1456 |
| 0.040000 | 0.3186 | 0.05547 | 0.3245 |

The [raw data](proxy64_d12_init.tsv) also include the original down-projection initialization at 0.02 and two smaller hidden scales. Initial RMS alone cannot establish an optimal learning rate, initialization or decay.
