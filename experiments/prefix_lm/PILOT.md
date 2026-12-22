# First experiments on packed FineWeb-Edu

[Run list](pilot.tsv) · [Full protocol](PROTOCOL.md) · [Cost grid](tables/README.md) · [Widest-only benchmark](README.md#widest-exit-against-dense-gpt)

For the complete static E0 study, follow the [48-model training plan](INDIVIDUAL.md). The mixed pilot below has its own six-head LR decision and includes width-sharing runs. Reuse overlapping static results only when the resolved recipe, data order, seed and evaluation match.

**Start with 2.5B input tokens per run and seed 42.** Confirm the [1B learning-rate and CompleteP results](ONE_BILLION.md), then test learned residuals and the trade-off between depth and width. Reserve 5B for comparisons that survive screening. The 2.5B runs below are planned.

## Run order

| Stage | What to train | New runs | Estimated A100-hours | Decision |
|---|---|---:|---:|---|
| A | Two peak learning rates for 6 heads at 3 layers | 2 | 2.98 | Confirm a base rate at the full pilot horizon |
| B | W-add, W-block6, W-full | 3 | 28.10 | Choose which residuals merit more training |
| C | 3 heads at 12 layers, 4 and 5 heads at 3 layers | 3 | 5.31 | Test one matched inference budget |
| D | 1 and 4 heads at 12 layers, 1 and 2 heads at 3 layers | 4 | 7.82 | Check two more budgets using A and C as well |
| **Total** | **3 width runs, 8 static shapes and 1 extra learning rate** | **12** | **44.20** | **Decide whether to expand the grid** |

The three B runs process 7.50B tokens in aggregate. All twelve process 30.00B, with each run seeing the **same** 2.50B inputs. Totals exclude short tuning probes, confirmation seeds, data loading, communication, compilation, evaluation and checkpoints. The [timings](#timing-assumptions) predate CompleteP. Remeasure the scaled variants before reserving hardware. If compute is tight, W-add plus A and C answer the first depth question in six runs for about 16.56 A100-hours.

### A · Confirm the peak LR at 2.5B

Compare the two finalists from the [three-layer study](DEPTH_TUNING.md), `3.7e-3` and `4.1e-3`, at six heads and three layers. Start fresh with the 2.5B schedule. Pick the lower validation CE at 2.5B, confirming close decisions with paired seeds. Resolve `probe_winner` in the TSV to that value. Reuse the selected static checkpoint in D. Record the choice as a six-head selection. The [1B width comparison](WIDTH_TRANSFER.md) favored 0.0041 on average at six heads and 0.0037 for both seeds at twelve heads.

Use [one peak LR across widths, depths and residual variants](DEPTH_TUNING.md#how-we-transfer-the-rate). For the CompleteP runs set `completep_base_depth=3` and scale the residual branches and block AdamW epsilon using the physical depth. Omit the field for ordinary pre-LN and both AttnRes controls. The [100M AttnRes results](DEPTH_TUNING.md#which-rate-works-across-residual-variants) provide context for interpreting the shared-rate comparison. Stage A selects the LR using only pre-LN.

Before expanding to the full grid, check stability at widths 1 and 12 and on the intended multi-exit objective. Keep the selected LR fixed for these checks. Record loss, gradient norms and any non-finite updates. No separate AttnRes or per-width LR sweep is planned.

### B · Does learned residual mixing pay for itself?

Train all 12 widths at layer 12 with label-only cross-entropy (CE). Start with W-add. Pair CompleteP additive residuals with the two learned residual variants under the same optimizer recipe. An optional additional unscaled pre-LN run would isolate the effect of CompleteP at 2.5B. All models have 12 layers, 768 channels, 12 heads and a tied 50,257-token classifier.

| Run | Residual | Parameters | Synthetic input tokens/s | A100-hours at 2.5B |
|---|---|---:|---:|---:|
| W-add | Additive pre-LN | 85,511,424 | 83,919 | 8.28 |
| W-block6 | Prefix-safe AttnRes, six sublayers per group | 85,529,856 | 73,496 | 9.45 |
| W-full | Prefix-safe AttnRes, one sublayer per source | 85,529,856 | 66,936 | 10.38 |

Both readers add one 64-channel query slice per width block at each read. Compare all 12 validation losses and throughput. For screening, average CE equally over the four narrowest widths and check width 12 separately. Report each candidate's gain as additive CE minus candidate CE. Also compare the curves at **equal total forward FLOPs** using each residual's own [costs](tables/forward.tsv) and only overlapping ranges.

For this pilot, keep W-add as the control. Advance a reader if its narrow mean improves by at least 0.01 nat/token and its widest regression is at most 0.01. If both pass and their narrow means differ by less than 0.01, prefer the faster one. Confirm close decisions with paired seeds 43 and 44. If neither passes, continue the depth study with additive residuals. Record layer update norms, angular distance and logit-lens CE at the endpoint. For learned residuals also log attention entropy, embedding mass and recent-source mass by width.

The [dense GPT speed comparison](README.md#widest-exit-against-dense-gpt) stays at one supervised exit, 12 heads and 12 layers for Prefix-LM. Keep the parameter-matched and same-width dense references. A width run here supervises twelve exits and answers a different question.

### C–D · Can a shallower model use a fixed inference budget better?

Each `S(k,d)` is a separately trained, physically trimmed triangular pre-LN model with `k` heads and `d` layers. Let `I(k,d)` denote its validation CE. An early exit from a deeper checkpoint cannot supply this measurement.

1. **C.** Compare `S(3,12)` with `S(4,3)` directly. The latter costs 2.7% less. Include `S(5,3)` to estimate the three-layer CE at precisely the reference cost. Check interpolation against the discrete result before expanding.
2. **D.** Use the same procedure at widths 1 and 4. If C is inconclusive, these additional budgets test whether the result depends on width. Stop for investigation on unstable training or incompatible controls.

All costs below are additive **MFLOPs per input token**, with 1,024-token causal attention and the vocabulary projection included. The [brackets](tables/matches.tsv) determine the upper weight `a = (C − low) / (high − low)`. Use unrounded costs in analysis.

| Stage | 12-layer reference | Cost C | Lower 3-layer point | Upper 3-layer point | a |
|---|---:|---:|---:|---:|---:|
| C | k = 3 | 31.095168 | k = 4 at 30.253568 | k = 5 at 38.554240 | 0.101389 |
| D | k = 1 | 9.185408 | k = 1 at 7.121024 | k = 2 at 14.536960 | 0.278371 |
| D | k = 4 | 43.819520 | k = 5 at 38.554240 | k = 6 at 47.149824 | 0.612556 |

```text
Three-layer loss at C    I3(C) = (1 − a) I(lower_k,3) + a I(upper_k,3)
Gain from three layers    D3(k) = I(k,12) − I3(C)
Width sharing penalty     Jw(k) = W-add(k) − I(k,12)
```

Interpolate CE within a depth. Never extrapolate. Keep signed results. A positive `D3` favors three layers. A gain above `max(0, Jw)` also covers the positive width-sharing penalty. Show paired uncertainty and the neighboring deployable exits alongside each estimate.

## What earns the next run?

The thresholds here are proposals to freeze before looking at validation CE. One seed screens for promising comparisons. For confirmation use the paired seeds in the [protocol](PROTOCOL.md), show each seed's difference and keep seed spread separate from validation uncertainty.

1. **Check intermediate depths at 2.5B.** Three layers may be too shallow. Complete the same three budgets with ten independent additive runs, widths 1–5 at depths 6 and 9. Prioritize the budgets with the largest positive gain. A negative three-layer result alone cannot rule out a six- or nine-layer win.
2. **Decide on joint training.** Compute `D = I(k,12) − min_d I_d(C)` including depth 12 itself. Recompute the minimizing depth per bootstrap draw. If at least one anchor shows `D > max(0, Jw)` beyond uncertainty, confirm that comparison with seeds 43 and 44. If no depth helps, stop before the 48-exit run. If depth helps but falls short of the penalty, report that distinction and prioritize the [E2 checkpoint diagnostics](PROTOCOL.md).
3. **Measure recovery at 2.5B.** Reuse W-add. Train the additive depth-only control (width 12 at layers 3, 6, 9, 12) and joint model (all 48 combinations). Use a single shared head, uniform width weights and depth weights 0.1, 0.2, 0.3, 0.4. Repeat for a selected reader only with its own matched width control, static baselines and FLOPs. Recompute brackets for that residual. The broader 18-run AttnRes comparison in [study.json](../../configs/prefix_lm/study.json) is optional.
4. **Extend to 5B.** At a confirmed budget require a joint gain `W(k) − best_joint_CE(C)` of at least half of `D` and a joint regression of at most 0.01 nat/token at **every** full-depth width, including width 12. Advance the matched set of static brackets, W, depth-only and joint together. Confirm promising results across seeds. If intervals cross a decision margin, label the result inconclusive.
5. **Expand only after replication.** The sparse pilot covers 18 distinct static shapes once intermediate depths are included. The complete additive grid needs 30 more per seed with compatible runs. Use [E0–E4](PROTOCOL.md) for the full grid, 10B and 20B horizons, and selection of up to four real exits per quality–FLOPs or quality–latency frontier. Lock choices on validation before measuring final test CE.

## Recipe and checks before training

The [TSV](pilot.tsv) is a planning manifest. The model and training templates need these overrides before launch.

- Start with [gpt2_small.json](../../configs/prefix_lm/gpt2_small.json) and apply the [residual map](../../configs/prefix_lm/study.json) and TSV exit lists. For additive mode leave the unused group size at 1. For each static run set `hidden_size=64k`, `intermediate_size=256k`, both head counts to `k` and `num_hidden_layers=d`. Keep the tied head, hierarchical LayerNorm and no dropout. Use `triangular_backend="cublas"`, `classifier_backend="auto"` and 1,024-target tiles. Keep `loss_type="cross_entropy"` and `membership_normalized_gradients=false`. Reserve [HSD with gradient scaling](../../configs/prefix_lm/gpt2_small_preln.json) for a separate ablation.
- Overlay [train.toml](../../configs/prefix_lm/train.toml) with four data-parallel replicas, batch size 4 per GPU, 16 accumulation steps, length 1,024, and 9,537 updates. This gives 262,144 input tokens and 261,888 shifted targets per update, or 2,500,067,328 inputs and 2,497,625,856 targets per run. Use BF16 with FP32 reduction, gradient clipping at 1.0, AdamW with betas 0.9 and 0.95, epsilon `1e-8`, weight decay 0.1, 500 warmup updates and 10% linear cooldown.
- Use a unique output path per run, seed and horizon. Record resolved settings, code revision and any uncommitted diff, data manifest, batch hashes, kernel paths and hardware. Check that initial shared tensors match across paired runs. Run a short four-GPU smoke test with checkpoint replay before committing to 2.5B. Check finite gradients, matching batch order, per-exit CE and actual end-to-end throughput.
- Save full state **after step 8,583**, before the 954-update cooldown. For a 5B continuation restore this state into a fresh output directory with `training.steps=19073`, `checkpoint.initial_load_path` pointing to the parent's `checkpoint/step-8583` and `initial_load_model_weights_only=false`. This takes 10,490 further updates. Verify LR against the longer schedule, optimizer, RNG, loader and next batch against an uninterrupted run. Preserve step 17,166 for further extensions. The cooled 2.5B endpoint is for evaluation.

### Packed data and held-out scoring

Use the local `fineweb_edu_50b_gpt2` directory and `gpt2-tokenizer` under `../yoco-flame/datasets/`. The manifest identifies `karpathy/fineweb-edu-100B-gpt2-token-shards` revision `a33f75d78c7f74236fb03754ec1eb3cc77507d64`. Verify hashes against the manifest and check for overlap. Use `training.dataset="packed_bin"`, set `training.data_dir` to that corpus directory, remove `dataset_name`, use split `train`, `num_workers=0`, `streaming=false` and `varlen=false`. Train on seeded fixed windows of `train.bin`. EOT remains an ordinary token inside each window. Keep this series separate from the raw Hugging Face document split in the full protocol.

| Use | Half-open token range of `val.bin` | Windows | Valid targets |
|---|---|---:|---:|
| Validation | [0, 33,554,432) | 32,768 | 33,521,664 |
| Locked final test | [49,995,026, 83,549,458) | 32,768 | 33,521,664 |

The test start follows the first EOT (50256) at or after the file midpoint, in zero-based token offsets. Read only the specified ranges. The default packed validation reader covers the whole file. Implement the bounded evaluator before launch and spot-check it against fixed-exit forward passes. For quick checks use every eighth validation window starting at zero. Score all validation windows at each cooled endpoint.

For each exit sum next-token negative log likelihood and divide by the total count of valid targets. Save per-window sums, per-exit CE, measured tokens/s, peak memory and the [cost columns](tables/forward.tsv). Use 2,000 paired bootstrap samples of contiguous 32-window blocks for 95% intervals on this packed pilot. Use identical block draws across models. The full document-based protocol uses document resampling.

## Timing assumptions

These are short synthetic measurements for planning. Each row uses one A100 SXM4 40 GB, PyTorch 2.15.0+cu132, compiled blocks, BF16 autocast, four sequences of length 1,024, and identical random batches across models. Median elapsed time over 20 synchronized iterations follows five warmups. Each iteration includes zeroing gradients, forward, shifted loss, backward, clipping and a fused AdamW step at zero LR. Estimated GPU-hours equal `2,500,067,328 / tokens_per_second / 3,600`. Round only after summing. The planned distributed runs accumulate 16 microbatches between optimizer steps. Replace these estimates with measured four-GPU rates before booking long jobs.

| Training arm | Additive tokens/s | Block6 tokens/s | Full tokens/s |
|---|---:|---:|---:|
| Widest only, one exit | 147,126 | 117,347 | 102,831 |
| Width only, 12 exits | 83,919 | 73,496 | 66,936 |
| Depth only, 4 exits, current implementation | 9,756 | 9,565 | 9,432 |
| Depth only, temporary single-exit loss probe | 90,367 | 78,021 | 69,780 |
| Joint, 48 exits | 32,387 | 30,486 | 29,209 |

**Resolve the depth-only bottleneck before scheduling it.** In [readout.py](../../custom_models/prefix_lm/readout.py), `exit_widths=[12]` with four depths uses the sparse fallback. It forms 12 classifier contributions per depth and selects the last cumulative output. The temporary probe reused `single_exit_loss` once per depth, weighted by `d / 30`. On one small synthetic case with an ignored label, the absolute CE difference was below 0.0001 nat/token and the largest relative gradient L2 difference was below 0.003 in BF16. The probe is outside the repository. Integrate only after checking multiple shapes, loss and gradient parity, tied weights, ignored labels, memory and distributed throughput.

At the measured rates, adding a 2.5B additive joint run costs about **21.44 A100-hours**. Additive depth-only costs **71.19** on the current path or **7.69** at the probe rate. Neither is included in A–D.
