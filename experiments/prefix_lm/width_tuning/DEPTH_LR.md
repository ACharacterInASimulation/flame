# Testing the inverse-square-root learning rate prediction

**Proposal for review. No runs submitted.** Use independent additive pre-LN models. This note covers the depth experiment at width 64. The [earlier budget](TRANSFER_BUDGET.md) used a 128-channel proxy. Its run counts describe a different design.

## What the prediction means

Let $L$ be the number of Transformer blocks and $\eta_3$ the measured best stable peak base LR at three layers, for the same width, initialization rule, optimizer and token budget. Riccardo's proposed search center is

$$
c_L=\eta_3\sqrt{3/L}.
$$

This makes $c_3=\eta_3$ and $c_{12}=\eta_3/2$. Every layer in a run uses the same depth factor. The within-run warmup, plateau and cooldown are unchanged. Use a residual multiplier of 1 and keep the baseline AdamW epsilon for every depth.

For each target depth train at $c_L\,2^{j/2}$ with $j=-2,-1,0,1,2$. These five peaks are symmetric on a logarithmic axis. The lower and upper endpoints have geometric mean $c_L$. Each column is a separate run. The values below illustrate $\eta_3=0.0024$, from a [previous restart](../WIDTH64_RECOVERY.md) with different optimizer settings. Recompute the grid from the new proxy result before training.

| Layers | Half | Divide by √2 | Predicted center | Multiply by √2 | Double | Unchanged LR control |
|---:|---:|---:|---:|---:|---:|---|
| 6 | 0.0008485 | 0.0012000 | **0.0016971** | 0.0024000 | 0.0033941 | Already in grid |
| 9 | 0.0006928 | 0.0009798 | **0.0013856** | 0.0019596 | 0.0027713 | Add 0.0024000 |
| 12 | 0.0006000 | 0.0008485 | **0.0012000** | 0.0016971 | 0.0024000 | Already in grid |

## Controls and selection

1. **Establish the reference.** At width 64, depth 3, the proposed proxy comparison crosses base LRs (0.0006, 0.0012, 0.0024, 0.0048) with hidden initialization standard deviations (0.005, 0.01, 0.02, 0.04), holding base weight decay at 0.1. Those ranges are study choices. Fix the tied embedding initialization. Use the same hidden parameterization at every depth, including the FFN down rule if using the [hidden-layer adaptation](README.md#2-which-parts-of-μ-elastic-transfer). With reference width 64 the hidden row ratio is $q_r=r$. Test the implementation and transfer to 128 channels before extrapolating further. At width 64 there is only one row, so no within-matrix width scaling is tested.
2. **Freeze the recipe for the depth comparison.** Keep the selected initialization rule, base weight decay, width, tied head, attention backend, precision, optimizer, clipping, dataset and schedule fixed. Vary only the peak base LR within each depth. Pair seeds 45 and 46, matching initial draws and data order across LR candidates for each seed and shape. Train for 9,537 updates at 262,144 input tokens per update, including 500 warmup and 954 cooldown updates. Score the same development windows after cooldown. Reserve an independent evaluation split and seed for the final comparison.
3. **Compare three outcomes per depth.** Report validation cross-entropy at the unchanged peak $\eta_3$, the predicted peak $c_L$ and the best stable sampled peak. Compare them within the same depth. Record each seed and both mean loss gaps to the best candidate. A failed seed disqualifies that setting. Inspect sustained clipping, Q/K growth and loss spikes with the [numerical checks](../NUMERICAL_AUDIT.md). If a boundary wins, report the uncertainty and price an extension before extrapolating. Avoid extrapolating beyond a known instability. A provisional transfer tolerance is 0.01 nats per target averaged over seeds, with both seeds stable. Two seeds give limited precision.
4. **Check the weight-decay interaction.** PyTorch AdamW multiplies each decayed parameter by $1-\eta_t\lambda$ before the adaptive update. At the 12-layer center and fixed WD, the shrinkage per step is half the three-layer value at the corresponding step. At 12 layers cross the three rates $c_{12}/\sqrt2,c_{12},c_{12}\sqrt2$ with base WD 0.05, 0.1 and 0.2. Reuse the three WD 0.1 cells for each seed. The center at WD 0.2 exactly matches the reference shrinkage schedule at WD 0.1. Report whether the LR ranking changes. A material change warrants extending the joint sweep before claiming that depth accounts for the LR shift. A fixed-initialization sweep also leaves depth–initialization interactions open.

The deployed rate can differ from the predicted center. For wider models the proposed hidden-weight rule divides that depth's selected base LR by $q_r$ and multiplies the base WD by $q_r$. This preserves the LR–WD product across hidden rows. Our tied embedding and classifier need a shared rule. The trainer currently supports row-wise initialization separately, and still needs the coupled optimizer implementation. A later joint-depth model will need one update rule per shared parameter.

## Estimated incremental costs

Use one A100 per run and the old [64-channel timing rows](transfer_hours.tsv). These estimates include validation. Actual times may change with the optimizer and attention backend.

| Scope | New runs | A100-hours | With 20% margin |
|---|---:|---:|---:|
| Three-layer LR × initialization proxy, if run | 32 | 32.2 | 38.6 |
| Depth sweep including the constant LR control | 32 | 79.3 | 95.1 |
| Twelve-layer LR × WD check, reusing six runs | 12 | 39.8 | 47.7 |

Width transfer checks, retries, range extensions, the final grid and joint training are excluded. No new run is authorized by this note.

## What the literature supports

- [Stanford CS312, Assignment 2, Problems 4.1 and 4.2](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf#page=18) compares a transferred rate against a local sweep at fixed width and asks how WD affects the interpretation. Its Depth-μP recipe also changes the residual multiplier and block Adam epsilon. Our LR-only hypothesis preserves ordinary pre-LN.
- [CS312, Problem 2](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf#page=6) uses joint LR–WD grids across token budgets. The 12-layer check adapts this design to a different question.
- [ShellElastic §3.2](https://arxiv.org/pdf/2610.15124#page=6) studies width with shared depth. [Figure 3](https://arxiv.org/pdf/2610.15124#page=9) and [Appendix H](https://arxiv.org/pdf/2610.15124#page=44) vary LR, initialization and WD separately.
- [CompleteP, Table 4](https://arxiv.org/pdf/2505.01618#page=24) uses zero WD in the 300M-token depth comparison and adjusts WD in its compute-optimal study. [Kosson et al.](https://arxiv.org/pdf/2510.19093#page=1) show why WD matters for width transfer in their experiments.
- [Cerebras' μP guide](https://www.cerebras.ai/blog/the-practitioners-guide-to-the-maximal-update-parameterization) separates activation checks from empirical LR transfer. [Fabian Schaipp's AdamW guide](https://fabian-sp.github.io/posts/2024/02/decoupling/) explains the constant-product comparison.
