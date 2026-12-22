# Does the six-head learning rate transfer across widths?

**Scope.** The independent checks here covered widths 64, 384 and 768 with two rates. They did not sweep initialization or test late instability on the 2.5B schedule. See the [per-trial limitations](width_tuning/previous_runs.tsv) and [proposed search at all 12 widths](width_tuning/README.md).

[Per-run results](width_transfer.tsv) · [Original sweep](DEPTH_TUNING.md) · [1B depth comparison](ONE_BILLION.md) · [Training code](tune_depth.py) · [Paired comparisons](compare_trials.py)

**The 1B comparison selected 0.0037 as the common peak LR.** At 1B tokens, 0.0041 had the lower mean loss at six heads. At twelve heads, 0.0037 won both seeds and reduced mean CE by 0.00755 nat per target. The one-head model was sensitive to the seed. The longer seed-42 one-head run subsequently diverged at 0.0037. See [the matched restarts](WIDTH64_RECOVERY.md) before using that result for longer schedules.

The [μ-Elastic check on independent models](MU_ELASTIC.md#numerical-check-on-individual-models) measures how block-wise scaling changes initial activations and the first AdamW update. All training results below use a uniform peak LR within each model.

## Independent widths at 1B tokens

| Heads | Hidden size | Parameters | Mean CE at 0.0037 | Mean CE at 0.0041 | Lower CE for seed 43 | Lower CE for seed 44 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 3,432,064 | **5.12778** | 5.14094 | 0.0041 | 0.0037 |
| 6 | 384 | 22,804,224 | 4.01332 | **4.00626** | 0.0037 | 0.0041 |
| 12 | 768 | 50,916,864 | **3.79249** | 3.80004 | 0.0037 | 0.0037 |

To pick one rate, we considered the largest increase in mean CE relative to the better of the two rates at each width. At 0.0037 the largest increase was **0.00706** at six heads. At 0.0041 it was **0.01316** at one head. The equal-weight mean over the three widths also favored 0.0037 (4.31120 vs 4.31575), although its winner changed with the seed. This is a practical starting point for a controlled comparison. The [six-layer CompleteP result at six heads](ONE_BILLION.md) still favors 0.0041.

The paired differences below are CE at 0.0037 minus CE at 0.0041, so positive values favor 0.0041. [Validation block intervals](DEPTH_TUNING.md#measurement) condition on the trained seeds. They cannot quantify uncertainty across new seeds.

| Heads | Seed 43 | Seed 44 | Mean | Paired 95% validation interval for the mean |
|---:|---:|---:|---:|---:|
| 1 | +0.10212 | −0.12843 | −0.01316 | [−0.01358, −0.01272] |
| 6 | −0.00141 | +0.01553 | +0.00706 | [+0.00680, +0.00736] |
| 12 | −0.00444 | −0.01066 | −0.00755 | [−0.00779, −0.00731] |

## What the width comparison tests

We chose 0.0041 at six heads and tested it against the other finalist, 0.0037, at one and twelve heads. These are the narrowest and widest models in the proposed grid. Every model is an independently trained three-layer triangular pre-LN Prefix-LM with one supervised exit. Changing the number of heads changes both the hidden size (`64k`) and the FFN size (`256k`). Head size stays at 64. The CompleteP depth multiplier equals one throughout.

The experiment reuses the four six-head runs from the [original 1B study](ONE_BILLION.md). The other eight runs start from scratch. Both rates use seeds 43 and 44 at every width. At a given width and seed the two rates start from the same initialization. Within a seed, training batches match across widths. All runs use the same confirmation validation windows.

Each run uses 3,815 updates of 262,144 packed FineWeb-Edu inputs, or 1,000,079,360 inputs in total. The [AdamW recipe](DEPTH_TUNING.md#measurement) uses a 200-step warmup, a stable plateau and a 10% linear cooldown. We score the final model on 29,331,456 next-token targets. The screen and final test windows are excluded. The rates are compared **within** a width, using mean validation cross-entropy (CE) in nats per target.

We verified data and schedule fingerprints against the six-head controls, reloaded all eight new final models and reproduced the saved scores exactly on the first, middle and last validation batches. Ordinary PyTorch CE agreed to within 0.000001 nat per target on those batches.

This tests the ordering of two rates at three widths. It cannot identify the optimum at each width or establish transfer to deeper models, AttnRes, longer budgets or joint training. The fixed-width runs disable membership normalization. With only one supervised width its multiplier would be one everywhere.

## Why the one-head result needs caution

At one head, 0.0041 reduced perplexity by 9.71% for seed 43 and raised it by 13.70% for seed 44. The two-seed mean CE masks that reversal. We reloaded the last recovery checkpoint at step 3,584 and scored it on the same validation set. The two seeds already favored different rates at that point. Both losing runs exceeded the gradient norm limit of 1.0 at every logged point during cooldown.

| Seed | Peak LR | CE at update 3,584 | CE at update 3,815 | Logged cooldown norms above 1.0 |
|---:|---:|---:|---:|---:|
| 43 | 0.0037 | 5.15437 | 5.17757 | 13/13 |
| 43 | 0.0041 | 5.13725 | **5.07545** | 0/13 |
| 44 | 0.0037 | 5.12869 | **5.07800** | 2/13 |
| 44 | 0.0041 | 5.24360 | 5.20643 | 13/13 |

The counts use the pre-clip gradient norms logged every 32 updates from 3,456 through 3,808 and at update 3,815. They cover a sample of cooldown steps. This diagnostic cannot isolate the cause of the loss gap. Membership normalization was off in all four runs.

## Shared widths at 100M tokens

**The preferred rate changed when we enabled membership-normalized gradients (MNG).** With MNG off, 0.0041 had lower mean CE across the 12 widths. With MNG on, 0.0037 won at widths 3 through 12 and gave the best overall mean. The [per-width table](shared_widths.tsv) reports all 48 scores. Each column represents a single trained network.

| Peak LR | Mean CE, MNG off | Mean CE, MNG on | CE reduction from MNG | Widths improved by MNG |
|---|---:|---:|---:|---|
| 0.0037 | 5.51198 | **5.47737** | 0.03460 | 2–12 |
| 0.0041 | **5.50327** | 5.49939 | 0.00387 | 2–12 |

![Enabling MNG changes which learning rate wins. Both rates improve with MNG on widths 2 to 12 and regress at width 1.](shared_widths.svg)

At width 1, MNG raised CE by 0.01328 at 0.0037 and 0.01411 at 0.0041. Width 1 performed best with 0.0041 and MNG off. At width 12, 0.0037 and MNG on gave the best CE (5.39877). Choose the target width distribution before drawing a conclusion from the mean.

Four three-layer models trained all 12 widths together with equally weighted next-token CE. Each used seed 42, 384 updates, 100,663,296 input tokens, a 20-step warmup, 10% linear cooldown and global norm clipping at 1.0. The initial loss, training batches and 4,190,208 validation targets matched across runs. Each endpoint uses its own width-specific projection of the shared hidden state.

We reloaded all four models and reproduced the stored CE exactly on the first, middle and last validation batches. Running each width independently in BF16 on these batches gave a maximum absolute difference of 0.00029 nat per target across the 144 checks.

This is a one-seed check on the original screening windows. The width comparison above used a tenfold longer schedule and different seeds. These four runs supervise only the last layer and use label CE throughout. The full 48-exit objective, AttnRes and hierarchical self-distillation each change the experiment.

## Does membership normalization affect AdamW?

**Yes, it can change the update in multi-width training.** For a fixed gradient multiplier, AdamW's first and second moments largely cancel the scaling. The [derivation](../../custom_models/prefix_lm/README.md#membership-normalization-and-adamw) shows how epsilon and global clipping affect that cancellation. [Prefix-LM §3.2](https://arxiv.org/pdf/2611.41819#page=6) reports a small effect in the authors' AdamW experiments.

We [replayed](check_mng.py) 16 warmup updates (4,194,304 input tokens, seed 43) with all 12 widths supervised by CE at layer three. The reference model used a global norm limit of 1.0 and no membership normalization. At each step we copied its raw accumulated gradients to three other optimizers before applying each variant's scaling and clipping. This isolates the optimizer response from differences in future gradients.

| Global gradient clipping | Steps clipped without normalization | Steps clipped with normalization | Relative difference in net update |
|---|---:|---:|---:|
| Disabled | 0/16 | 0/16 | 0.45% |
| Norm limit 1.0 | 16/16 | 16/16 | 4.28% |

For each clipping setting, we measured the L2 distance between the two net parameter changes divided by the L2 norm of the change without membership normalization. The percentages describe the update vectors over these 16 steps. They provide no estimate of a change in final validation loss. Both clipped runs exceeded the norm limit on every step, but the ratio of their pre-clip norms varied across steps.

## Reproduction

From the Flame root, use a fresh directory for each training run. For the independent models vary `--width` over 1 and 12, `--seed` over 43 and 44, and `--lr` over 0.0037 and 0.0041.

```bash
data=../yoco-flame/datasets/fineweb_edu_50b_gpt2
python -m experiments.prefix_lm.tune_depth \
  --data "$data" --output exp/prefix_lm/replay/k1-d3-s43-lr41 \
  --width 1 --depth 3 --residual completep --seed 43 --lr 0.0041 \
  --steps 3815 --confirm --checkpoint-interval 256 --save-final
```

For the shared-width screen, repeat at each rate with and without `--mng`. The trial writes an array of validation batch losses in `width_ce.npy`, with one column per width in ascending order. The last command runs the separate optimizer diagnostic.

```bash
python -m experiments.prefix_lm.tune_depth \
  --data "$data" --output exp/prefix_lm/replay/shared-s42-lr37-mng1 \
  --width 12 --all-widths --depth 3 --residual completep --seed 42 --lr 0.0037 \
  --steps 384 --checkpoint-interval 128 --save-final --mng

python -m experiments.prefix_lm.check_mng --data "$data"
```
