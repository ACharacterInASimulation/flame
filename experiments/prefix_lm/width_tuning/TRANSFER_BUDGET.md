# Testing width and depth transfer in independent Prefix-LMs

**Estimate for review, 22 December 2026. No runs submitted.** I recommend authorizing only the first 20 runs initially, with a budget of 25 A100 GPU-hours. Stop there if the learning rate selected at width 128 fails at width 64. This proposal replaces the 300M-token screen for this study. The earlier manifests describe a different experiment.

## Run count and time

Each run is one physical model, one peak base learning rate and one seed, trained on one A100 40 GB. Keep 2,500,067,328 input tokens, 9,537 updates, 262,144 tokens per update, 500 warmup updates and a full 954-update linear cooldown. Use the same FineWeb-Edu stream per seed, tied embeddings, ordinary additive pre-LN and one supervised exit throughout. Use paired seeds 45 and 46 for tuning.

| Decision | Shapes in channels × layers | Rates per shape | Seeds | Runs | Estimated A100 GPU-hours |
|---|---|---:|---:|---:|---:|
| Does transfer work down to 64? | 128 × 3 and 64 × 3 | 5 | 2 | 20 | 20.3 |
| Does it hold at larger widths? | 384 × 3 and 768 × 3 | 3 | 2 | 12 | 20.0 |
| Select a base LR per remaining depth | 128 × 6, 128 × 9, 128 × 12 | 5 | 2 | 30 | 68.8 |
| Check width transfer at depth | 64 × 9, 64 × 12, 768 × 12 | 3 | 2 | 18 | 63.4 |
| **Tuning if all stages proceed** | | | | **80** | **172.5** |
| Optional fresh evaluation | All 12 widths × 4 depths | 1 | 1 | 48 | 121.6 |
| **Tuning and fresh evaluation** | | | | **128** | **294.1** |

With a 20% planning margin the first stage takes about **25 GPU-hours**, all tuning **207 GPU-hours**, and tuning plus a fresh grid **353 GPU-hours**. The width checks alone cost about 48 GPU-hours with the margin. Four dedicated A100s would take about 6 hours for the first stage, 54 hours for tuning or 91 hours including evaluation. Eight would take approximately 4, 30 or 49 hours respectively. These estimates schedule longer runs first within each stage and include waiting for the other runs in that stage to finish. They exclude queue time and review pauses.

The [timing table](transfer_hours.tsv) records all 48 historical shapes. For each, multiply the hours between writing `trial.json` and `result.json` by the number of planned runs. This includes validation and most setup. The original BF16 64 × 3 run provides timing even though it failed on quality. Its FP32 replacement took much longer. The remaining times include observed machine contention. The old grid used SDPA and CompleteP above depth three. The new optimizer, GPU load and attention backend may change costs. The estimate takes no credit for short CUDA Graph benchmarks. Re-estimate from the first stage before scaling up. Extra LR candidates, repeated failures, matched baseline sweeps, implementation work, 5B extensions and joint training are outside this budget.

## What would count as transfer?

1. **Choose on the proxy alone.** Set the reference width to 128. At three layers test five base LRs given by $0.0012 \times 2^{j/2}$ for $j=-2,-1,0,1,2$, approximately 0.00060, 0.00085, 0.00120, 0.00170 and 0.00240. In the proposed hidden-weight rule the first 64-channel row gets twice the base LR. The center therefore reproduces the first-row rate 0.0024 from the [successful restart](../WIDTH64_RECOVERY.md). The rest of that run's parameterization differs. Use the same grid at width 64, but select the transferred LR using only width 128. Keep both seeds and all attempts visible.
2. **Check transfer against local alternatives.** Compare the transferred LR with the best stable candidate at each test width. At widths 384 and 768 test the transferred value and its two neighbors at factors $1/\sqrt{2}$ and $\sqrt{2}$. Require stability on both seeds and a mean validation cross-entropy gap of at most 0.01 nats per target, about 1% in perplexity. This is a proposed practical threshold. Report both seed-wise differences. Two seeds give limited statistical precision. A proxy winner at a grid boundary or a clear advantage for an outer challenger needs a separately priced extension before claiming transfer. A collapse at the transferred LR stops promotion.
3. **Tune depth independently.** For each depth $L$ use the five factors from step 1 around $\hat\eta_{0,3}\sqrt{3/L}$ and select the best stable mean across the two seeds at width 128. The centers relative to three layers are 0.707, 0.577 and 0.500 for 6, 9 and 12 layers. Repeat the three-rate local check at the deep shapes above. The earlier 64 × 9 and 128 × 9 trajectories ended at validation CE 8.102 and 6.592 with final pre-clip norms above 100,000. These are failed runs. Their causes remain unresolved.
4. **Hold back evaluation.** If the checks pass, freeze the four base rates. Use a fresh seed and disjoint held-out data for the 48 independent models. The proposed sample checks leave some width–depth combinations untested until evaluation. A shared trunk will need a separate joint-training LR check.

Keep the attention backend and precision fixed across comparisons. Track loss, clipping, pre-clip norms and Q/K RMS during the plateau. Investigate anomalies against the [math attention reference](../FLASH_ATTENTION.md) before promoting a setting. A finite final loss alone is insufficient.

## What carries over from the papers?

[ShellElastic Table 1](https://arxiv.org/pdf/2610.15124#page=4) and [Appendix C.5](https://arxiv.org/pdf/2610.15124#page=25) support testing the block-row rule. The proxy in [Tables 7–8](https://arxiv.org/pdf/2610.15124#page=28) has 128 hidden channels. A 64-channel head or block in a larger model does not measure a 64-channel independent model. The published setup uses untied embeddings, RMSNorm and Q/K normalization. Our embeddings and classifier share one tensor, so they cannot use two different AdamW rules.

Test a **hidden-layer adaptation**. For one-based row $r$, set $q_r=64r/128$. Use hidden-weight LR $\eta_{0,L}/q_r$ and decay $\lambda_0 q_r$. Use weight std $\sigma_0/\sqrt{q_r}$ for QKV, attention output and FFN up. Use $2\sigma_0/\sqrt{q_r}$ for FFN down and multiply the matrix product by 1/4 before adding bias. Keep the tied tensor, learned positions, norms and biases on the baseline optimizer rule with the base LR. A controlled first comparison could use $\sigma_0=0.02/\sqrt{2}$ so the first QKV row starts at std 0.02. This choice fixes the initial scale for an LR transfer test. It leaves the optimal initialization open. The existing row-initialization flag alone does not implement this optimizer. Check updates, checkpoint resume and prefix equivalence before training.

With [our CompleteP implementation](../../../custom_models/prefix_lm/config_prefix_lm.py), the first three layers use a branch multiplier of 1 in a three-layer model and 0.25 in a twelve-layer model. A single shared forward pass cannot reproduce both conventions. Ordinary pre-LN retains the same residual computation at each exit. The proposed depth scaling changes only the LR search center. This comparison can test transfer within the adapted recipe. Establishing superiority over conventional AdamW would require a matched control sweep.
