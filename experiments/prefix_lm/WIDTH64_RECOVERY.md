# One-head pre-LN stability

**Follow-up on 22 December.** At step 7,681, switching only the BF16 attention backend changed the pre-clip norm from 1,882,499 to 0.7878. Removing the custom projections, normalization and FLA loss preserved this effect. See the [numerical audit](NUMERICAL_AUDIT.md) for the fixed-input comparisons, two implementation fixes, wider-model checks and limits on causal attribution.

**22 December result.** Both three-layer restarts completed 2.5B successfully. The common-LR FP32 attention run also completed 5B. The separate twelve-layer BF16 baseline diverged. See the [48-model recipe](TRAINING_RECIPE.md) for the full set of controls.

On 21 December 2026 the seed-42, 64-channel, three-layer run at peak LR 0.0037 completed 2.5B inputs with **validation CE 9.15044**. Treat this endpoint as a failed run. Its first large logged gradient spike occurred at update 4,320, about 1.13B inputs. The pre-clip norm rose from 8.91 at update 4,288 to 362.72 at 4,320 and 2,675.99 at 4,352. Training CE reached 7.73 by 4,384. Clipping at 1.0 kept the updates finite through the collapse.

The [earlier width check](WIDTH_TRANSFER.md) tested two rates at width 64 with seeds 43 and 44. Those runs ended at update 3,815, after a 200-step warmup and a cooldown. Each rate had one seed with sustained clipping. The grid uses seed 42, 500 warmup steps and a plateau through update 8,583. At depth three the CompleteP multiplier is one. There is one supervised exit, with membership normalization disabled.

## What the replay established

In exact softmax attention, adding the same vector to every key shifts every unmasked score in one row by the same amount. The attention distribution stays fixed. The gradient with respect to that shared key shift should be zero. A residual gradient measures numerical error, although it cannot establish what first drove the queries and keys to grow.

The [A100 replay](check_attention_precision.py) captures BF16 queries, keys, values and the upstream gradient from the first four validation windows. It feeds those identical tensors to BF16 FlashAttention, FP32 efficient SDPA and an explicit FP64 reference. The table reports the joint L2 error in the query and key gradients divided by the reference norm. A value of 1 means the error has the same norm as the reference. Ratios can become large when the exact gradient approaches zero.

| Channels × layers | Seed | Step | Layer / head | Q RMS | K RMS | BF16 error | FP32 error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 × 3 | 44 | 3,584 | 2 / 1 | 3.55 | 4.29 | 0.00467 | 0.00000307 |
| 64 × 3 | 43 | 3,584 | 2 / 1 | 29.57 | 6.52 | 0.01268 | 0.000155 |
| 64 × 3 | 42 | 7,680 | 2 / 1 | 4,333 | 4,276 | 652.16 | 4.90 |
| 256 × 12 | 42 | 3,840 | 4 / 1 | 469 | 426 | 3.90 | 0.159 |
| 768 × 12 | 42 | 2,560 | 2 / 2 | 628 | 572 | 14.43 | 0.764 |

All rows use peak LR 0.0037. The last two are snapshots during training. By step 8,583 the pre-clip norms of those wider models had fallen to 0.5481 and 0.1435 respectively. They reached 2.5B validation CE of 3.97643 and 3.48502. A loss spike alone does not decide whether a model has recovered.

In a second replay, we changed the whole attention branch at fixed weights and accumulated gradients on the actual next 262,144 training inputs. At step 7,681 in the failed run the pre-clip norm was 1.88 million with BF16 and 752 million with FP32. Changing the projection precision also changes the inputs to attention. Once the weights have diverged, switching precision can make the next update worse. At the earlier 256-channel checkpoint, the same comparison reduced the norm from 5.37 to 1.66.

These observations identify attention as a source of numerical amplification. They leave the initial trigger open. [Chen et al.](https://arxiv.org/abs/2609.34272) analyze related gradient errors in FlashAttention-3. Our A100 measurements use PyTorch SDPA and do not establish the same kernel defect.

## Matched restarts

Slurm step `24903.5` started both runs at 23:09 Dubai time on 21 December. They shared two allocated GPUs with the original grid. Use separate timings for throughput comparisons.

| Attention | Peak LR | Pre-clip norm at step 4,320 | 2.5B val CE | 5B val CE | Use |
|---|---:|---:|---:|---:|---|
| BF16 | 0.0037 | 362.7161 | 9.15044 | — | Failed control, preserved |
| BF16 | 0.0024 | 1.7144 | **4.92973** | — | Lower-LR comparison |
| FP32 | 0.0037 | 1.2058 | 4.99528 | **4.82467** | Selected grid row |

The lower rate gave the best 2.5B result by 0.06555 nats versus FP32 attention at the common LR. Its 5B behavior is unknown. Slurm step `24903.10` extended the FP32 candidate from 8,583 updates. Both budgets passed the checks, and the grid adopted the FP32 pair at 08:01 Dubai time on 22 December.

Both start from the original seed-42 initialization and replay the same packed examples, validation set, schedule, clipping and AdamW settings. Compare each restart with the original to isolate its intervention. Comparing the two restarts directly changes both LR and precision.

The [trainer](tune_depth.py) flag `--fp32-attention` disables autocast for the [pre-LN attention path](../../custom_models/prefix_lm/layers.py), including normalization, QKV projection, SDPA and the output projection. MLP and classifier autocast stay enabled. The model uses FP32 parameters. The default BF16 recipe retains the old checkpoint metadata. Precision is recorded on opt-in trials and checked on resume and extension. Compiled CUDA traces confirmed BF16 FlashAttention and FP32 efficient SDPA respectively.

## Twelve-layer failure and numerical sensitivity

The 64 × 12 BF16 run was still near training CE 4.8 at step 6,880. At step 7,456 the loss was 6.22 and the pre-clip norm was 126.36. By the 5B branch point at 8,583 the loss was 7.86 and the norm was 20,282. It finished 2.5B with validation CE 7.66299. The failed state is already present before cooldown. At the 09:50 snapshot no matched restart had been run at this depth.

We loaded each checkpoint in FP64 on CPU, evaluated the first four validation windows, and recomputed attention probabilities after rounding only Q and K to BF16. For the layer with the largest absolute score at 2.5B, the [per-layer data](width64_rounding.tsv) show the following.

| Model | Layer | Q RMS | K RMS | Mean total variation after rounding Q and K |
|---|---:|---:|---:|---:|
| 64 × 3, BF16, 0.0037 | 2 | 4,782 | 4,750 | 0.921 |
| 64 × 3, BF16, 0.0024 | 1 | 13.98 | 19.94 | 0.193 |
| 64 × 3, FP32 attention, 0.0037 | 2 | 4.78 | 5.11 | 0.009 |
| 64 × 12, BF16, 0.0037 | 3 | 1,162 | 1,114 | 0.827 |

Total variation is half the sum of absolute probability differences within a causal attention row. The mean excludes the first position, which has only one legal key. Values near one indicate that rounding moves almost all probability mass. This probes sensitivity at fixed weights, separately from the A100 backward replay. The three-layer experiments support two ways to avoid collapse on seed 42. They leave the twelve-layer remedy untested. CompleteP's depth multiplier is one at three layers, so depth scaling alone cannot explain both failures.

## Continuation and provenance

The working directory is `exp/prefix_lm/individual/grid-s42/diagnostics/width64/recovery-s42`. It contains the training snapshot and checksums, `launch.sh`, `jobs.log`, `observe.log`, `continue.sh`, `continuation.log` and separate `bf16-lr0.0024` and `fp32-lr0.0037` directories. Each has its own logs, training states and attention measurements. The parent directory contains `replay.tsv`, `replay-12x12.tsv` and `replay-{42,43,44}.tsv`. The observer retains periodic optimizer checkpoints including the region of the original failure.

The original 5B task is reserved in both queue waves. The [recovery check](check_width64_recovery.py) verifies the common LR, precision, initialization, corpus, training hash, validation scores and saved state files. The following thresholds are local screening heuristics for this model. Earlier healthy one-head scores were near 5.08.

- Require full validation CE below 5.5.
- At the pre-cooldown checkpoint and final update, inspect each set of eight most recent logged values. Require median training CE below 5.5, median pre-clip gradient norm below 5 and peak norm below 100.
- On success at 2.5B, continue the FP32 run from step 8,583 with its optimizer and scheduler to step 19,073 in allocation 24903. Apply the same checks at steps 17,166 and 19,073.
- Only if both horizons pass, preserve the original directory under `bf16-lr0.0037` and link the grid row to the verified FP32 pair. `selection.json` records the precision exception and both checks. Report that row separately in analyses requiring uniform precision.
- If either check fails, keep the original excluded and the grid incomplete. The lower-LR control cannot automatically replace a grid row.

To inspect live results from the repository root, use the experiment Python environment.

```bash
diag=exp/prefix_lm/individual/grid-s42/diagnostics/width64
rec="$diag/recovery-s42"
for log in "$rec"/*-lr0.*/2.5B.log; do
    printf '%s  ' "$log"
    grep '^step=' "$log" | tail -1
done
tail -5 "$rec/continuation.log"
python -m experiments.prefix_lm.check_attention_precision \
    ../yoco-flame/datasets/fineweb_edu_50b_gpt2 "$diag/s42-7680/resume.pt"
```
