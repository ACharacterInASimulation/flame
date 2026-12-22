# Prefix-LM learning-rate sweeps and transfer

**Scope of the early sweep.** These screens used 384 channels and the original fixed initialization. The two finalists were picked by manual refinement. See the [per-trial limitations](width_tuning/previous_runs.tsv) and [planned width-specific search](width_tuning/README.md) before transferring the results.

[All trials](depth_tuning.tsv) · [Study settings](../../configs/prefix_lm/study.json) · [Trial code](tune_depth.py) · [Paired comparison](compare_trials.py) · [Model details](../../custom_models/prefix_lm/README.md#completep-across-depth) · [Experiment plan](PILOT.md)

**We selected a peak AdamW learning rate of 0.0041 at six heads and 1B tokens.** We chose it on the three-layer pre-LN model and checked it at six layers. It gave the lowest mean validation cross-entropy (CE) at three layers and won both seeds at six layers with CompleteP. The [follow-up at one and twelve heads](WIDTH_TRANSFER.md) favors **0.0037 as a common starting rate** for the three-layer static grid. The two recommendations answer different questions.

## Which rates did we sweep?

All **40 original tuning runs** used a static triangular Prefix-LM with six heads, 64 channels per head, hidden size 384 and FFN size 1,536. Each model trained from scratch on packed FineWeb-Edu with one supervised exit, next-token CE and no membership gradient normalization. The three-layer pre-LN runs used `completep_base_depth=3`. At that depth the multiplier is one, so they also serve as the ordinary pre-LN baseline.

Each row lists the peak rates actually run **per seed**. The last two columns give the rate with the lowest mean validation CE in that row and its score in nats per target. Compare rates within a row. The [measurement details](#measurement) give exact token counts, validation subsets and schedules.

| Tokens per run | Model | Layers | Peak LRs tested | Seeds | Runs | Best LR | Best CE |
|---|---|---:|---|---|---:|---:|---:|
| 100M | Pre-LN, initial sweep | 3 | 0.0003, 0.0006, 0.0012, 0.0017, 0.0024, 0.0034, 0.0048, 0.0068 | 42 | 8 | 0.0034 | 5.22849 |
| 100M | Pre-LN, refinement | 3 | 0.0028, 0.0031, 0.0037, 0.0041 | 42 | 4 | 0.0037 | 5.19630 |
| 100M | Block6 AttnRes | 3 | 0.0024, 0.0034, 0.0037, 0.0041 | 42 | 4 | 0.0037 | 5.21619 |
| 100M | Full AttnRes | 3 | 0.0024, 0.0034, 0.0037, 0.0041 | 42 | 4 | 0.0034 | 5.21177 |
| 100M | Ordinary pre-LN | 6 | 0.0024, 0.0034 | 42 | 2 | 0.0034 | 5.25372 |
| 100M | CompleteP pre-LN | 6 | 0.0024, 0.0034 | 42 | 2 | 0.0034 | 5.22283 |
| 300M | Pre-LN | 3 | 0.0037, 0.0041 | 43, 44 | 4 | 0.0041 | 4.30309 |
| 1B | Pre-LN | 3 | 0.0037, 0.0041 | 43, 44 | 4 | 0.0041 | 4.00626 |
| 1B | Ordinary pre-LN | 6 | 0.0037, 0.0041 | 43, 44 | 4 | 0.0041 | 3.89202 |
| 1B | CompleteP pre-LN | 6 | 0.0037, 0.0041 | 43, 44 | 4 | 0.0041 | 3.88615 |

## Why 0.0041?

1. **Screen at 100M.** The first eight rates yielded 0.0034. The [first six-layer check](#initial-transfer-check-at-100m-tokens) used that rate and 0.0024. Four extra rates at three layers put 0.0037 and 0.0041 first and second among all twelve pre-LN candidates. The short screen also favored 0.0037 as a [common rate across residual variants](#which-rate-works-across-residual-variants).
2. **Choose on three layers.** At [300M](#300m-token-confirmation) and [1B](ONE_BILLION.md#which-peak-learning-rate-worked-at-three-layers), 0.0041 beat 0.0037 on mean CE by 0.00540 and 0.00706 respectively. Seed 43 preferred 0.0037 and seed 44 preferred 0.0041 at both budgets. The longer runs reused the same two seeds and validation windows.
3. **Test transfer at six layers.** At 1B, moving from 0.0037 to 0.0041 reduced CE with CompleteP by 0.00958 for seed 43 and 0.00676 for seed 44. Ordinary pre-LN gained only 0.00024 on average and the seeds disagreed. A separate [comparison at fixed LR](ONE_BILLION.md#did-scaling-help-at-six-layers) found that enabling CompleteP improved mean CE by 0.00587 at 0.0041 and worsened it by 0.00206 at 0.0037.

## How we transfer the rate

We transfer the **peak LR**. Each independent model starts with fresh weights and optimizer state. At a given token budget, we hold the batch size, warmup, cooldown and token order fixed across matched runs. This measures performance under a common training recipe. A model could do better with its own LR.

The depth proposal (§6.1) takes its common LR from an existing twelve-layer reference. We could not verify that GPT-2 rate, so we selected ours on the three-layer model. The 0.0041 value comes from our packed-data experiments.

| Target | What changes | Evidence |
|---|---|---|
| CompleteP pre-LN at a new physical depth `D` | Keep the peak LR. Set `completep_base_depth=3`. Multiply each attention and MLP branch output by `3 / D`. Apply the same factor to AdamW epsilon inside the blocks. | Tested at 3 and 6 layers. The 9- and 12-layer settings are projections. |
| Static model at a new width `k` | Keep the peak LR and head size 64. Set hidden size to `64k` and FFN size to `256k`. Apply no width-dependent LR multiplier. | [Tested at 1, 6 and 12 heads](WIDTH_TRANSFER.md) for 1B tokens. The ordering changed with width. |
| Ordinary pre-LN control, Block6 or Full AttnRes | Use the same peak LR as matched CompleteP pre-LN. Omit `completep_base_depth` and keep AdamW epsilon at `1e-8` throughout. | AttnRes had only the 100M screen. No separate AttnRes sweep is planned. |
| Shared width, depth or joint model | Use one optimizer schedule for all exits, including all 48 in the joint model. CompleteP uses the physical model depth for every exit. | See the [shared-width screen](WIDTH_TRANSFER.md#shared-widths-at-100m-tokens). Transfer to multiple depths remains open. |

For example, a standalone three-layer pre-LN model and a twelve-layer CompleteP model would both peak at **0.0041** under the 1B recipe. The standalone model uses a branch multiplier of 1. The twelve-layer model uses 1/4 even at its three-layer exit. Its block AdamW epsilon is `2.5e-9`. The [depth table](#depth-scaling) lists all four settings.

**For the planned 2.5B pilot**, stage A compares 0.0037 and 0.0041 on the three-layer, six-head pre-LN model. The rate with lower validation CE replaces `probe_winner` for every subsequent row of [pilot.tsv](pilot.tsv). No 2.5B result is included here.

The [trial script](tune_depth.py) takes the peak from `--lr`. Its `--residual` options are `completep` for scaled pre-LN, `add` for ordinary pre-LN and `block6` or `full` for AttnRes. For a Flame job, set `optimizer.lr` explicitly in the resolved job. The `0.0003` in [train.toml](../../configs/prefix_lm/train.toml) is a provisional template value.

## 300M-token confirmation

**0.0041 had the lower mean loss, but each peak LR won one seed.** Keep both 0.0037 and 0.0041 in the [2.5B pilot](PILOT.md). The two-seed mean favored 0.0041 by 0.00540 nat/token, equivalent to a 0.54% reduction in perplexity. The direction changed between seeds, so the evidence for a single rate across training runs is weak.

Both rates trained from scratch on the three-layer, six-head additive model for 299,892,736 input tokens per run. At three layers the CompleteP multiplier is 1. Each run scored the same 29,331,456 validation targets excluded from the short screen. The table shows CE in nats/token. A positive difference favors 0.0037.

| Training seed | CE at 0.0037 | CE at 0.0041 | CE at 0.0041 minus CE at 0.0037 | Paired 95% validation interval |
|---|---:|---:|---:|---:|
| 43 | **4.30392** | 4.31202 | +0.00810 | [+0.00770, +0.00845] |
| 44 | 4.31305 | **4.29416** | −0.01890 | [−0.01946, −0.01836] |
| Mean | 4.30849 | **4.30309** | −0.00540 | [−0.00572, −0.00512] |

The mean interval conditions on **these two trained pairs**. It quantifies sensitivity to the validation sample. It cannot resolve the seed reversal. There is no 300M measurement of the previous 0.0034 baseline. The earlier interrupted attempts stopped before evaluation and are excluded. Each completed run saved a checkpoint at step 576 and resumed for the remaining 568 updates.

## 100M-token screen

The initial eight-rate sweep favored 0.0034. Four additional three-layer pre-LN runs filled the gap between 0.0024 and 0.0048. **0.0037** gave the lowest cross-entropy (CE) among all twelve rates. At this horizon it improved on 0.0034 by 0.03219 nat/token and on 0.0041 by 0.01450. All screening runs share seed 42.

![Learning-rate sweep for pre-LN with a closer view of the four rates tested on all three residual variants](lr_sweep.svg)

| Peak LR | Validation CE, nats/token | Perplexity |
|---:|---:|---:|
| 0.0003 | 5.88853 | 360.88 |
| 0.0006 | 5.57907 | 264.82 |
| 0.0012 | 5.33111 | 206.67 |
| 0.0017 | 5.26859 | 194.14 |
| 0.0024 | 5.24503 | 189.62 |
| 0.0028 | 5.23631 | 187.97 |
| 0.0031 | 5.24134 | 188.92 |
| 0.0034 | 5.22849 | 186.51 |
| **0.0037** | **5.19630** | **180.60** |
| 0.0041 | 5.21081 | 183.24 |
| 0.0048 | 5.37166 | 215.22 |
| 0.0068 | 5.44656 | 231.96 |

The conditional 95% validation intervals for the two improvements are [0.03129, 0.03306] and [0.01378, 0.01527], respectively. Rate selection used these windows. The confirmation uses fresh seeds and disjoint windows, though adjacent packed windows can contain portions of the same document.

### Which rate works across residual variants?

The table compares validation CE on the same three-layer model shapes, held-out windows and seed. Each bold entry is the lowest in that row.

| Three-layer model | 0.0024 | 0.0034 | 0.0037 | 0.0041 |
|---|---:|---:|---:|---:|
| Pre-LN | 5.24503 | 5.22849 | **5.19630** | 5.21081 |
| Block6 AttnRes | 5.24415 | 5.22558 | **5.21619** | 5.22214 |
| Full AttnRes | 5.23928 | **5.21177** | 5.21607 | 5.25528 |
| Largest increase over each row's minimum | 0.04873 | 0.03219 | **0.00430** | 0.04351 |

At 0.0037, Full AttnRes gave up 0.00430 nat/token relative to its best measured rate, 0.0034. At 0.0041 its gap grew to 0.04351. This single-seed screen shows why a shared-rate comparison cannot establish the best attainable loss for each residual variant. Neither AttnRes variant has a 300M or 1B result.

## Initial transfer check at 100M tokens

The six-layer controls compared the **original** two finalists. The last column shows the reduction from using 0.0034 instead of 0.0024, with a paired 95% validation interval.

| Model | Layers | CE at 0.0024 | CE at 0.0034 | Reduction in nats/token |
|---|---:|---:|---:|---:|
| Pre-LN at base depth | 3 | 5.24503 | 5.22849 | 0.01655 [0.01560, 0.01747] |
| Block6 AttnRes | 3 | 5.24415 | 5.22558 | 0.01857 [0.01764, 0.01946] |
| Full AttnRes | 3 | 5.23928 | 5.21177 | 0.02751 [0.02662, 0.02840] |
| Unscaled pre-LN | 6 | 5.27012 | 5.25372 | 0.01641 [0.01555, 0.01725] |
| CompleteP pre-LN | 6 | 5.22648 | 5.22283 | 0.00365 [0.00283, 0.00440] |

At six layers, CompleteP improved over ordinary pre-LN by 0.03089 nat/token at the winning LR and 0.04365 at the lower LR. Both parameterizations preserved the ranking. The smaller gap between rates with CompleteP needs confirmation across seeds.

The [1B depth check](ONE_BILLION.md) and [width comparison](WIDTH_TRANSFER.md) cover the two new finalists, 0.0037 and 0.0041. Deeper AttnRes, the 48-exit objective and the 2.5B schedule remain separate questions.

## Depth scaling

Use the depth rules from [CompleteP, Table 1](https://arxiv.org/pdf/2505.01618#page=4) with α = 1 and the width held fixed. A run with three layers determines the base peak LR. The complete model depth determines the branch multiplier and the AdamW epsilon inside its blocks. Apply the multiplier to each attention and MLP output before adding it to the residual stream. All four depths keep the **same peak LR**.

| Physical depth | Branch multiplier | Block AdamW epsilon | Other AdamW epsilon |
|---:|---:|---:|---:|
| 3 | 1 | 1e-8 | 1e-8 |
| 6 | 1/2 | 5e-9 | 1e-8 |
| 9 | 1/3 | 3.3333e-9 | 1e-8 |
| 12 | 1/4 | 2.5e-9 | 1e-8 |

Set `completep_base_depth=3` in an additive pre-LN model JSON. Leave the field unset for plain additive baselines and both AttnRes variants. A joint twelve-layer pre-LN model uses 1/4 for all its exits, even when stopping at layer three. Changing the multiplier per exit would invalidate the shared hidden states.

At the base depth this is ordinary pre-LN. Only a deeper comparison can test transfer. The experiment keeps hierarchical norms, triangular matrices, the tied GPT-2 head, learned positions, SDPA scaling and Flame's uniform weight decay. The [authors' implementation](https://github.com/EleutherAI/nanoGPT-mup/blob/completep/model.py) also supports changes to width and optimizer groups. We isolate the depth-dependent terms. For [Attention Residuals](https://arxiv.org/pdf/2603.15031), using the same LR is an empirical control. Its learned residual mixing has different dynamics.

## Measurement

The [results table](depth_tuning.tsv) contains 24 screening trials, four 300M confirmations and twelve 1B trials. Each trains an independent six-head model (384 hidden, 1,536 FFN) from scratch with 262,144 inputs per update. Each uses one A100, compiled BF16 blocks, FP32 master weights, the project's fused single-exit loss and 64 accumulated microbatches of four 1,024-token sequences. We replay the same four partitions as the [packed pilot](PILOT.md#packed-data-and-held-out-scoring) on one GPU. The three-layer additive model has 22,804,224 trainable parameters.

| Setting | Steps | Input tokens per run | Warmup | Seeds | Validation windows | Scored targets per run |
|---|---:|---:|---:|---|---:|---:|
| Screen | 384 | 100,663,296 | 20 | 42 | 4,096 | 4,190,208 |
| Confirmation | 1,144 | 299,892,736 | 60 | 43, 44 | 28,672 | 29,331,456 |
| [1B transfer check](ONE_BILLION.md#reproduction) | 3,815 | 1,000,079,360 | 200 | 43, 44 | 28,672 | 29,331,456 |

AdamW uses betas 0.9 and 0.95, base epsilon `1e-8`, decay 0.1, clip norm 1.0 and initialization standard deviation 0.02. The TorchTitan scheduler uses 10% linear cooldown. Both rates within each seed share initialization and training order. A new seed changes both. The screen scores every eighth row beginning at zero. Confirmation scores the remaining seven rows in each group of eight. Both readers are bounded to the first 32,768 validation rows. The final test split stays locked.

Rank rates by mean next-token CE. Perplexity is the exponential of mean CE. Compare rates within the same horizon and validation subset. The 1B trials reuse the confirmation validation windows and seeds. For paired intervals, divide the original validation range into 128 blocks of 256 windows. Each contributes 32 scored windows during screening and 224 during confirmation. Resample the 128 blocks with replacement 2,000 times using seed 42. Use the same block draws for both training seeds. Report percentiles 2.5 and 97.5 of the paired differences. These intervals capture validation variability conditional on the observed seeds. They do not measure variation over new training seeds.

## Reproduction

Run from the repository root with Flame's CUDA dependencies and the packed pilot directory. One command trains one trial. Each output directory must be new.

```bash
python -m experiments.prefix_lm.tune_depth \
  --data ../yoco-flame/datasets/fineweb_edu_50b_gpt2 \
  --output exp/prefix_lm/replay/three-layer \
  --width 6 --depth 3 --residual completep --lr 0.0037
```

Use `--depth 6` for the transfer check, `--residual add` for unscaled pre-LN, or `--residual full` or `block6` for AttnRes. For the longer study, add `--confirm`, select `--seed 43` or `--seed 44` and run each seed at both 0.0037 and 0.0041. The code writes the resolved model config, trial settings with dataset fingerprints, validation loss per four-window batch and aggregate metrics. Start longer runs from scratch with their own schedules.

For the 300M runs, use `--pause-after 576` to save a midpoint checkpoint including optimizer, scheduler, update and RNG state. Run the same command again in the same output directory with `--resume` replacing `--pause-after 576`. The trainer checks the configuration and data fingerprints and continues at update 577. It saves metrics at the endpoint.

To compare saved trials under the original run IDs, run the following from the repository root. A positive difference favors the second trial in each pair.

```bash
root=exp/prefix_lm/depth_tuning
python -m experiments.prefix_lm.compare_trials \
  --pair "$root/confirm-pre3-s43-41" "$root/confirm-pre3-s43-37" \
  --pair "$root/confirm-pre3-s44-41" "$root/confirm-pre3-s44-37"
```

### Checkpoint replay

In a separate Flame test, two A100s trained the six-layer model with a peak LR of 0.0034 for four updates of 8,192 tokens. We loaded the full step-2 checkpoint into a fresh output path and replayed the final two updates. Both runs retained AdamW epsilons of 1e-8 and 5e-9. In ordinary BF16 mode, logged final losses were 8.5118 uninterrupted and 8.5117 resumed. With `--training.deterministic` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` on both legs, all 77 model tensors and 228 optimizer tensors matched exactly. Use this setting for an exact replay check. A change in scheduler horizon still needs a separate check before extending from 2.5B to 5B.
