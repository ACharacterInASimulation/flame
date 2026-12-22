# Training the 48 independent Prefix-LMs

[Tuning and final recipe](TRAINING_RECIPE.md) · [48-row hyperparameter table](individual_hyperparameters.tsv) · [Original run list](individual_models.tsv) · [Plan generator](plan_individual.py) · [1B depth results](ONE_BILLION.md) · [1B width results](WIDTH_TRANSFER.md) · [Cost matches](tables/matches.tsv)

**The 48-model grid launched on 21 December 2026 at 21:56 Dubai time.** All models use seed 42, one physical width and depth, CompleteP pre-LN with base depth 3 and peak LR **0.0037**. The three-layer rows use `add` because the CompleteP multiplier is exactly one. Each model has separately cooled 2.5B and 5B endpoints. The queue reuses three verified calibration runs and trains 45 new shapes.

**Stability exceptions, 22 December.** At 64 channels the original three-layer and twelve-layer BF16 runs diverged. The three-layer grid row now points to a verified FP32-attention rerun at 0.0037, with CE 4.99528 at 2.5B and 4.82467 at 5B. Mark it as a precision exception. Exclude the failed twelve-layer endpoint (CE 7.66299) from quality comparisons. See the [checkpoint evidence and matched restarts](WIDTH64_RECOVERY.md).

## Selected recipe and calibration results

Validation cross-entropy in nats per target, lower is better. Each entry uses 33,521,664 validation targets. Matching pairs passed the initialization, training stream, schedule and validation checks in [compare_trials.py](compare_trials.py).

| Heads | Layers | Pre-LN recipe | Peak LR | 2.5B CE | 5B CE | Reused |
|---:|---:|---|---:|---:|---:|---|
| 6 | 3 | Ordinary | 0.0037 | 3.91173 | 3.86220 | Yes |
| 6 | 3 | Ordinary | 0.0041 | 3.91078 | 3.86168 | |
| 12 | 3 | Ordinary | 0.0037 | 3.66917 | 3.60789 | Yes |
| 12 | 3 | Ordinary | 0.0041 | 3.67186 | 3.61166 | |
| 6 | 12 | Ordinary | 0.0037 | 3.72597 | 3.64740 | |
| 6 | 12 | CompleteP | 0.0037 | 3.68900 | 3.63408 | Yes |
| 6 | 12 | Ordinary | 0.0041 | 3.68193 | 3.61556 | |
| 6 | 12 | CompleteP | 0.0041 | 3.68127 | 3.61835 | |

The common-rate rule kept 0.0037 because 0.0041 won at six heads and lost at twelve heads in the three-layer comparison. At the selected rate, CompleteP lowered 12-layer CE by 0.03697 at 2.5B and 0.01332 at 5B. At 0.0041 the ranking reversed at 5B and ordinary pre-LN had the lowest CE for this deep shape. We chose the shared recipe on current results, before the proposed wide comparison and additional seeds. This is a one-seed choice for the grid. It leaves the robustness of the depth scaling open.

## Active run directories

The grid is under `exp/prefix_lm/individual/grid-s42/`. The frozen `runs.tsv`, source checksums, corpus manifest and `reference.json` identify this run. Links point to three existing models. Each [worker](run_individual.py) claims an unassigned endpoint on the shared filesystem before starting it. Slurm steps `24903.3` and `24904.5` started with four workers each.

Slurm controller job `25196` requests one CPU, 512 MB and zero GPUs. Its `afterany:24903:24904` dependency preserves the handoff after the original shell exits. It starts training only in `25191` and `25192` as each becomes available. In the grid directory, see `control-25196.log` for the handoff and `first-*.log` and `next-*.log` for the individual worker launches. Scheduling of the second wave depends on the cluster queue.

Workers prioritize the 2.5B endpoint for every model. Once those endpoints have been claimed, available workers can start 5B branches from verified parents. A worker can resume a partially completed budget with `resume.pt`. Each wave uses a unique claim directory shared by all its workers. A later wave can pick up an interrupted endpoint after the earlier wave stops. Do not run two waves concurrently.

From the Flame root, inspect the latest logged update for each new model and check completed results against the saved fingerprints.

```bash
root="$PWD/exp/prefix_lm/individual/grid-s42"
for log in "$root"/S*/*B.log; do
    [ -L "$(dirname "$log")" ] && continue
    printf '%s  ' "$log"
    grep '^step=' "$log" | tail -1
done
python3 -m experiments.prefix_lm.run_individual --check --root "$root" \
    --data ../yoco-flame/datasets/fineweb_edu_50b_gpt2 --wave first --stop-claiming 0
```

## First eight runs

Each calibration step ran four independent trials on four A100 40 GB GPUs. Both stages compared peak LRs 0.0037 and 0.0041. All eight finished both budgets by 20:43 Dubai time on 21 December.

| Stage | Start in Dubai | Step | Node | Models at each LR | Directory under `exp/prefix_lm/individual/` |
|---|---|---|---|---|---|
| depth | 14:33 | `24903.1` | gpu01 | 12 layers, 384 channels, ordinary and CompleteP pre-LN | `depth-s42/` |
| rate | 15:07 | `24904.3` | gpu09 | 3 layers, 384 and 768 channels, ordinary pre-LN | `rate-s42/` |

At three layers the CompleteP multiplier equals one. The rate check ran alongside the 12-layer comparison. Only the three-layer 2.5B validation scores determined the common LR. Each directory holds the source snapshot, run list, logs, settings and checkpoints for that group.

The depth proposal (§6.1, page 29) calls for one stable trajectory with separate cooldowns at 2.5B, 5B, 10B and a final endpoint at 20B. The [local pilot](PILOT.md) initially budgeted 2.5B per model. For this first comparison we scheduled the first two budgets together, keeping 2.5B as the main screening result. The 5B measurement tests whether the ranking persists. The [longer budgets](PROTOCOL.md#common-recipe-and-checkpoint-compatibility) remain available from the second stable checkpoint.

| Endpoint | Save full state after step | Finish cooldown at step | Additional updates including cooldown | Input tokens seen by endpoint |
|---|---:|---:|---:|---:|
| 2.5B | 8,583 | 9,537 | 9,537 from scratch | 2,500,067,328 |
| 5B | 17,166 | 19,073 | 10,490 from step 8,583 | 4,999,872,512 |

The [launcher](run_depth.sh) takes the stage (`depth` or `rate`) as its third argument. It first saves the 2.5B endpoint, then restores `2.5B/step-8583.pt` into a separate `5B/` directory and follows the longer schedule. The 2.5B cooldown never enters the 5B training history. Both use 500 warmup steps. The two endpoints together cost **20,027 updates per trial**, 954 extra updates over 5B alone (5.0%). Across eight trials that is **42.00B** training inputs including the repeated cooldown work. Three of these eight runs also count toward the 48-model grid.

From the Flame root, these commands show the latest training entry for each run.

```bash
root=exp/prefix_lm/individual
for log in "$root"/{depth,rate}-s42/S*/*.log; do
    printf '%s  ' "$log"
    grep '^step=' "$log" | tail -1
done
```

Inside each run directory, `2.5B.log` and `5B.log` track training. Within each budget directory, `trial.json` records settings and `result.json` appears once validation finishes. Compare models at the same horizon. The [paired comparison](compare_trials.py) checks the training stream fingerprint, initialization and validation identity before estimating the CE difference.

To reproduce one pair of endpoints, use a new output directory and a single GPU. The launch script runs this sequence for each combination.

```bash
data=../yoco-flame/datasets/fineweb_edu_50b_gpt2
out=exp/prefix_lm/replay/S06x12-completep-lr0.0037-s42
args=(--individual --data "$data" --width 6 --depth 12 --residual completep --lr 0.0037 --seed 42)
python -m experiments.prefix_lm.tune_depth "${args[@]}" --steps 9537 --output "$out/2.5B" &&
python -m experiments.prefix_lm.tune_depth "${args[@]}" --steps 19073 --extend-from "$out/2.5B" --output "$out/5B"
```

## What we know about CompleteP

CompleteP is a way to scale pre-LN with depth. It aims to carry a good learning rate from a shallow model to deeper ones. Lower loss for every fixed LR is a separate question. At six heads and 1B tokens we measured the following [paired results](ONE_BILLION.md#did-scaling-help-at-six-layers). Values are mean validation cross-entropy (CE) over seeds 43 and 44, in nats per target.

| Peak LR | 3 layers, either recipe | 6 layers, ordinary | 6 layers, CompleteP | Gain from scaling at 6 layers |
|---:|---:|---:|---:|---:|
| 0.0037 | 4.01332 | **3.89226** | 3.89431 | −0.00206 |
| 0.0041 | **4.00626** | 3.89202 | **3.88615** | +0.00587 |

The gains use unrounded scores. At 0.0041 both seeds benefited from scaling. At 0.0037 the seeds disagreed. At six heads, 0.0041 won on mean CE at three layers and kept that lead at six layers under **both** recipes. At three layers and twelve heads, [0.0037 won both seeds](WIDTH_TRANSFER.md). The [seed-42 results above](#selected-recipe-and-calibration-results) extend the comparison to twelve layers at six heads.

### What the papers change

- [Dey et al., Table 1 and footnote 4](https://arxiv.org/pdf/2505.01618#page=4) report stable depth transfer with α = 1. [Mlodozeniec et al., §2.1](https://arxiv.org/pdf/2512.22382#page=3) identified an embedding AdamW epsilon issue and extended the rules to shared QK norms. Dey et al. [corrected the table in v4](https://arxiv.org/abs/2505.01618). At fixed width the corrected embedding epsilon has no depth multiplier. Our [optimizer](../../custom_models/prefix_lm/modeling_prefix_lm.py) already leaves embeddings, the tied classifier and final norm at the base epsilon. There is no separate QK norm here.
- [Yao, Wu and Gao, Beyond Stability](https://arxiv.org/pdf/2612.26055#page=8) find that scaling the attention update also weakens its effect on the MLP in the same block. Their accumulated interaction measure decays as order 1/D for the tied CompleteP rule. The [theory covers initialization and one gradient update](https://arxiv.org/pdf/2612.26055#page=10). Their [larger-width intervention tests](https://arxiv.org/pdf/2612.26055#page=51) use 128 layers. Our 12-layer model still adds one quarter of each attention update before its MLP. The magnitude of any loss penalty here is unknown.
- For a direct diagnostic, replay the same validation batches through each [pre-LN block](../../custom_models/prefix_lm/layers.py) at initialization and at the endpoint. Let `x` be the incoming state, `a` the raw attention output and `F` the MLP including its input norm. Log `RMS(F(x + s·a) − F(x)) / RMS(F(x))` by layer, with a small denominator floor. This measures sensitivity to the current attention update. It is a local diagnostic, distinct from the paper's accumulated quantity. Keep it outside the training loop. CE decides the recipe.

We apply only the **depth** rules with base depth 3. At physical depths 3, 6, 9 and 12, CompleteP uses `s = 3 / D`, giving **1, 1/2, 1/3 and 1/4**. Multiply both residual branches and the block AdamW epsilon by `s`. Leave the peak LR unchanged. Ordinary pre-LN uses `s = 1` everywhere. A common LR across widths is an experimental control. We retain triangular projections, hierarchical LayerNorm and tied embeddings, without the full width-dependent μP recipe.

The [μ-Elastic derivation and independent-model checks](MU_ELASTIC.md) show why each triangular output block has its own fan-in even with a single loss. The proposed scaling changes initialization and optimizer groups, and the tied classifier conflicts with the paper's readout rule. Keep that ablation separate from this grid.

## Original calibration proposal

The first two stages and the common-LR rule below were used. The decision to start on the available results superseded the proposed wide and repeat stages. The other stages and criteria remain documented for possible follow-up experiments.

| Stage | Physical shape (heads, layers) | Trials | New runs | Grid rows retained |
|---|---|---|---:|---:|
| depth | (6, 12) | Both recipes × both LRs, seed 42 | 4 | 1 |
| rate | (6, 3), (12, 3) | Both LRs, seed 42 | 4 | 2 |
| wide | (12, 12) | Both recipes at the selected LR, seed 42 | 2 | 1 |
| repeat, conditional | (6, 12) | Both recipes at the selected LR, seeds 43 and 44 | 4 | 0 |

1. **Choose the common LR from the three-layer runs only.** Start at 0.0037. Switch to 0.0041 if it lowers endpoint validation CE at both widths. Record the four deep results separately so the rate choice cannot be driven by which method they favor.
2. **Compare like for like.** At the chosen LR let `gain = CE(ordinary) − CE(CompleteP)`. If the six-head gain is positive and the twelve-head gain is at least −0.003, run the paired repeats. Otherwise keep ordinary pre-LN. The other LR at six heads shows whether the ranking changes.
3. **Require a repeatable benefit.** Adopt CompleteP only if the six-head mean gain over seeds 42–44 is at least 0.003 nat/target and at least two seeds favor it. Keep the wide check above. The proposed 0.003 margin is about 0.3% perplexity, roughly half the earlier six-layer gain. Report every pair, including failures. A single wide seed only screens for regressions.
4. **Check stability before expansion.** Pause on non-finite losses or gradients, sustained clipping with rising CE, or a failed replay. Compare the narrow endpoints with their pre-cooldown checkpoints. The [one-head reversal](WIDTH_TRANSFER.md#why-the-one-head-result-needs-caution) makes a single seed unreliable there. Repeat disputed comparisons with paired seeds separately. Never mix a different LR or recipe into selected grid cells.

The proposal (§6.1) takes the LR from existing 12-layer checkpoints. Their exact recipe is unverified here. [Yang et al., Figure 16](https://arxiv.org/pdf/2310.02244#page=28) found an approximate inverse-square-root depth trend late in Megatron training. Our main comparison holds LR fixed. To bound shallow under-tuning before claiming a depth advantage, separately compare the six-head, three-layer baseline with up to `2 × LR`, the proposal's 12-to-3 prediction. Check stability first given the [weak 0.0068 screen](depth_tuning.tsv). If a gain exceeds seed variation on paired repeats, evaluate `LR(D) = LR(12) × sqrt(12 / D)` as a separate ordinary pre-LN series. Keep that sensitivity study outside the counts below.

## Train the independent models

Follow the independent triangular controls in [Prefix-LM, Appendix C.5.2](https://arxiv.org/pdf/2611.41819#page=21) and extend them to the proposal's four physical depths. Train from scratch at each shape. A truncated pass through a larger checkpoint cannot supply an independent result. The six-head, twelve-layer calibration run and two three-layer calibration runs passed the [compatibility audit](PROTOCOL.md#common-recipe-and-checkpoint-compatibility). These supply three shapes at both budgets.

| Stage after calibration | Additional seed-42 shapes (heads, layers) | New shapes | Grid complete |
|---|---|---:|---:|
| Reuse | Selected (6, 12), (6, 3), (12, 3) | 0 | 3/48 |
| wide | (12, 12) | 1 | 4/48 |
| narrow | (1, 3), (1, 12) | 2 | 6/48 |
| anchors | (3, 12), (4, 3), (5, 3), (2, 3), (4, 12) | 5 | 11/48 |
| middle | Heads 1–5 at 6 and 9 layers | 10 | 21/48 |
| finish | Remaining shapes, largest forward cost first | 27 | 48/48 |

These groups describe coverage. The first eight new workers took the wide, narrow and anchor models. Workers then prioritize large remaining models to reduce idle time. At 11 shapes, compare depths 3 and 12 at the total forward costs of (1, 12), (3, 12) and (4, 12). The ten middle rows complete the matched brackets for all four depths.

**Readout.** Use the [unrounded brackets](tables/matches.tsv) for additive residuals. At each 12-layer cost, interpolate CE between adjacent widths within one depth, include the actual 12-layer CE, and show the nearest deployable models. Never extrapolate. At total FLOPs, depths 3, 6 and 9 cover reference widths 1–7, 1–9 and 1–10 respectively. Report body FLOPs separately. Use 2,000 paired bootstrap draws of contiguous 32-window validation blocks, recomputing the best depth per draw. Report the per-seed differences separately. Confirm promising depth comparisons with seeds 43 and 44 before generalizing.

## Budget and scheduling

| Scope | Unique runs | Input tokens across runs | Approximate training FLOPs |
|---|---:|---:|---:|
| Grid at the 2.5B endpoint | 48 | 120.00B | 25.41 × 10¹⁸ |
| Grid through both cooldowns | 48 | 252.00B | 53.35 × 10¹⁸ |
| Both cooldowns including 8 calibration runs, 3 reused | 53 | 278.25B | 59.18 × 10¹⁸ |

The 45 new shapes account for 236.25B training inputs through both endpoints. The budget includes the repeated cooldown work. The models replay the same stream within a seed. The [FLOP estimate](FLOPS.md) uses three times analytic forward FLOPs per input token, excluding padding, optimizer, validation and checkpoint work. The 12-head, 12-layer model has **85,511,424** trainable parameters. The tied head counts once.

### Recipe and launch checks

- **Model.** Each row has `k` attention and KV heads, hidden size `64k`, FFN size `256k` and `D` physical layers. Use `exit_widths=[k]`, `exit_depths=[D]` and one ordinary next-token CE. Keep tied GPT-2 embeddings, learned positions, no dropout, no distillation and no membership normalization. Both variants use `residual_mode="add"`. The [trial script](tune_depth.py) maps `--residual completep` to `completep_base_depth=3`. Use its cuBLAS triangular backend and compiled blocks.
- **Data and schedule.** Follow the [packed split](PILOT.md#packed-data-and-held-out-scoring). Each update replays 64 microbatches of four 1,024-token sequences on one GPU in the same order as the four-replica pilot. Each of 9,537 updates has 262,144 inputs and 261,888 shifted targets. Total per model is **2,500,067,328 inputs** and **2,497,625,856 targets**. Use BF16 autocast, fused AdamW, betas (0.9, 0.95), base epsilon 1e−8, weight decay 0.1, norm clip 1.0, 500 warmup updates and 10% linear cooldown. The LR and data defaults in [train.toml](../../configs/prefix_lm/train.toml) belong to the raw-data template.
- **Data order.** The [runner](tune_depth.py) in `--individual` mode streams 64 updates per chunk. The optimizer step determines each replica's exact row cursor. A running hash of the consumed batches is saved with the checkpoint and final result. The dataset file checksums matched the manifest. All four first-step checkpoints shared one training fingerprint, and initialization and validation hashes matched.
- **Validation.** Score exactly the first 32,768 windows of `val.bin`, or 33,521,664 targets. Keep the final test range locked. Use the full-width model logits and FP32 cross-entropy, summing in FP64 per window. Save `val_nll.npy` with per-window sums and `val_ce.npy` with means over groups of four windows. Earlier screens and `--confirm` use smaller subsets.
- **Checkpoints.** Save the stable full state at each budget's fork and a rolling `resume.pt` after the first, every 256th and final update. Save cooled Hugging Face weights separately. Use `--resume` for same-horizon recovery. Use `--extend-from` with the prior budget directory and longer `--steps` for the next branch. This restores model, optimizer, schedule position, RNG and stream cursor. Keep the original launch arguments and source snapshot for recovery.
- **Verification.** The individual runs enable deterministic PyTorch algorithms. In a shortened GPU replay the 12-layer, six-head CompleteP run recovered after interruption and then branched from a stable checkpoint. It matched uninterrupted training exactly in weights, optimizer state, schedule, data hash and validation scores. A separate FP64 log-sum-exp check on reloaded six- and twelve-head test models agreed within 0.00000005 nat per target on the checked windows. The actual 2.5B and 5B schedules were also checked update by update against uninterrupted schedules.

## Inspect the plan

The [run list](individual_models.tsv) matches the selected CompleteP grid. Its step and FLOP columns describe the 2.5B endpoint. The calibration command prints the original proposal, including the optional comparisons. The last command previews the alternative ordinary pre-LN grid.

```bash
python3 -m experiments.prefix_lm.plan_individual --check
python3 -m experiments.prefix_lm.plan_individual --calibration --lr 0.0037
python3 -m experiments.prefix_lm.plan_individual --residual add --lr 0.0041
```

The [mixed pilot](PILOT.md) covers a separate width-sharing and AttnRes question. Its budget is separate. Apply no CompleteP scaling or separate LR sweep to AttnRes.
