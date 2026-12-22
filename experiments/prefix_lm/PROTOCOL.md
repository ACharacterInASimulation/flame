# Experiment protocol

[Project](README.md) · [2.5B pilot](PILOT.md) · [Design inputs](../../configs/prefix_lm/study.json) · [Cost grid](tables/README.md)

Use **held-out next-token cross-entropy in nats at matched total forward FLOPs** as the primary GPT-2 comparison. Lower is better. Keep training data exposure fixed. Report actual training work, body-only FLOPs, active non-embedding parameters, KV bytes and latency separately.

For packed data, use the [individual training plan](INDIVIDUAL.md) for the 48 E0 models. It tests both pre-LN recipes at 12 layers and checks the peak LR at two widths. The [mixed pilot](PILOT.md) has its own six-head LR selection for width sharing and AttnRes. Keep these packed comparisons separate from the raw-data recipe below. See the [packed-data LR sweeps](DEPTH_TUNING.md) and [width transfer results](WIDTH_TRANSFER.md) for the evidence behind both plans.

## Resolve the inputs

[study.json](../../configs/prefix_lm/study.json) describes a study, outside Flame’s job parser. Paths inside it are relative to the study file. The future planner starts with [gpt2_small.json](../../configs/prefix_lm/gpt2_small.json), overlays exactly one residual entry, resolves an arm, then writes one concrete model JSON and [job TOML](../../configs/prefix_lm/train.toml) per run. The checked-in templates describe the joint, Full AttnRes, seed 42 main run.

| Arm | Widths trained per update | Depths trained per update | Models per residual and seed |
|---|---|---|---:|
| static | One k | One d | 48 independent models, including 12 full-depth references |
| width | 1…12 | 12 | 1 |
| depth | 12 | 3, 6, 9, 12 | 1 |
| joint | 1…12 | 3, 6, 9, 12 | 1 |

- `each` expands an axis into independent singleton runs, `all` keeps its list in one run, and `max` selects only its last entry. Apply the Cartesian product of the two axes. Set `exit_widths` and `exit_depths` to the resulting lists. For a static shape physically trim to `H=64k`, `F=256k`, `num_attention_heads=num_key_value_heads=k` and `num_hidden_layers=d`. Retain the same triangle and normalization rule even when only one exit is supervised.
- `add` disables the reader and allocates no queries. `full` and `block6` use [prefix-safe queries](../../custom_models/prefix_lm/README.md). All three start with the same shared weights for a matched shape and seed. Use independent initialization streams by tensor name so adding queries cannot change shared draws.
- Write `exp/prefix_lm/<residual>/<arm-or-static-kXX-dYY>/seed<S>/<main-or-cooldown-budget>/`. Include the objective or ablation in the arm name for non-default runs. Save model JSON, resolved job, manifest, metrics and full training checkpoint. Set `job.dump_folder` and `model.config` accordingly. Reuse identical work across stages by hashing resolved settings, data, code revision and seed. Distinguish a fresh fork from a resume.

## Common recipe and checkpoint compatibility

The supplied draft sets the grid, GPT-2 scale, 1,024-token context, FineWeb-Edu sample and token budgets. [Prefix-LM §4 and Appendix C](https://arxiv.org/pdf/2611.41819v1) describe the ablation and a main-model schedule. The exact GPT-2 peak LR, split, batch and checkpoint provenance are unverified. The following are **provisional planning defaults**.

- Use the GPT-2 tokenizer (50,257 entries), learned positions, Pre-LN, tied head, no dropout and fixed 1,024-token chunks. Use non-streaming `sample-100BT`. Reserve the first 10,000 documents for validation, the next 10,000 for final testing and train on the rest. Split before shuffling and packing. Pin dataset and tokenizer revisions and hash the row lists, ordering, tokenization and boundary convention. Check held-out overlaps. Apply identical batches to every paired run.
- Use AdamW, peak LR `3e-4`, 500 warmup steps, a stable plateau and 10% linear cooldown. Start with eight data-parallel ranks × four sequences × eight accumulation steps = 256 sequences per update. Record input tokens and valid targets separately. The proposed job yields 262,144 input tokens per step. Recompute the schedule and checkpoint interval if global batch changes.
- Audit any existing `L_T`, width-only or Slimmable checkpoint against the data, schedule, objective, shape, masking, normalization, tokenizer, output tie, seed and budget. Verify a held-out loss after loading. No such artifacts are assumed present. Keep incompatible results in a historical series. If the original recipe is unavailable, train fresh matched controls and label these as a new study. Never substitute figure readings for checkpoint metrics.

| Target | Final update | Actual input tokens | Fork main after update | Extra updates |
|---:|---:|---:|---:|---:|
| 2.5B | 9,537 | 2,500,067,328 | 8,583 | 954 |
| 5B | 19,073 | 4,999,872,512 | 17,166 | 1,907 |
| 10B | 38,147 | 10,000,007,168 | 34,332 | 3,815 |
| 20B | 76,294 | 20,000,014,336 | Main schedule | 0 |

Run one 20B trajectory. Each smaller budget gets an independent cooldown from its last shared stable checkpoint. Set the child’s absolute final update in `training.steps`. Use `checkpoint.initial_load_path` pointing to the parent’s `checkpoint/step-<fork>` with `initial_load_model_weights_only=false` and a new output path. Restore optimizer, step, loader and scheduler progress. Preserve RNG state explicitly if needed. Check that the scheduler uses the child horizon and replays the same prefix batches as a standalone short run. The main run must continue on its own plateau. All four endpoints together cost 82,970 updates, about 21.75B input tokens. For an initial 2.5B pilot, store the pre-cooldown parent to permit extension.

The [packed individual runs](INDIVIDUAL.md#first-eight-runs) implement these forks with the single-GPU [trial runner](tune_depth.py). The first eight experiments cover 2.5B and 5B. With `--individual`, the 5B command takes `--extend-from <2.5B-directory> --steps 19073` and reads the full state at update 8,583. It protects step 17,166 for a possible 10B extension.

## Decision sequence

### E0 · Does the optimal depth fall at small budgets?

Train the additive triangular static grid first. The 12 widths at depths 3, 6 and 9 require 36 new runs per seed. Reuse the 12 full-depth models only after the compatibility check. A plain dense GPT-2 is an optional sanity baseline. It cannot stand in for a triangular reference.

The [packed-data tuning study](DEPTH_TUNING.md) uses `(k,d)=(6,3)` to select candidate peak LRs. For the CompleteP series, use a common peak LR and `completep_base_depth=3` for additive pre-LN. Multiply both residual branches and block AdamW epsilon by `3 / num_hidden_layers` at fixed width. Leave the field unset for AttnRes. Test the same LR as a matched control. Check the finalists at the target duration before expanding. Keep ordinary pre-LN results separate and record the physical depth and parameterization in every run manifest.

At each full-depth width budget `C(k,12)` read the exact bracketing shapes from [matches.tsv](tables/matches.tsv). Interpolate **loss**, linearly in the selected cost, between adjacent widths at the same depth. Use an exact match directly. `NA` means no bracket. Never extrapolate. Include the full-depth point itself. Track the minimizing depth and nearby discrete alternatives at all four budgets. H1 needs a reproducible shift toward shallower winners as budgets shrink, persisting at 20B. A body-only win identifies sensitivity to the classifier cost.

### E1 · Is the gain large enough?

For each residual family, budget, seed and token horizon, define `I(k,d)` as independent loss, `W(k)` as jointly trained width-only loss, and `I*(C)` as the best attainable interpolated static loss at cost `C`. At `C=C(k,12)` compute

```text
depth opportunity D(k)  = I(k,12) − I*(C)
width penalty Jw(k)     = W(k) − I(k,12)
total gap W(k) − I*(C)  = Jw(k) + D(k)
```

Keep signed penalties, including negative values. H2 asks whether `D` is comparable to or exceeds the positive part of `Jw` at the widths supported by H1. The historical width arm can screen this cheaply. Recompute with the CE-only width control for E3. The original [hierarchical self-distillation, Eq. 6](https://arxiv.org/pdf/2611.41819v1) supervises the widest output with labels and narrower outputs with detached adjacent teachers. Keep that objective distinct from label-only training.

### E2 · Diagnose checkpoints

- **E2a.** At 2.5B and 20B inspect all 12 widths, layer by layer. Record angular distance, norm of the change between consecutive layer outputs, raw branch norms and logit-lens CE with the frozen shared readout. For AttnRes measure source entropy, embedding mass and recent-source mass per query block. Use the same output reader for all depth probes. A zero-shot layer removal is diagnostic only.
- **E2b.** At 20B freeze the narrowest backbone, final norm and classifier, first Slimmable if available and then Prefix-LM. Clone the tied classifier before intervention. Train only bias-free nonlinear adapters with identical data and schedules. The lift `64→128→768` reads the full head. The residual control `64→832→64` reads the first 64 columns. Both have 106,496 weights and 212,992 matrix FLOPs/token. Report the extra classifier work for the lift (77.195M versus 6.433M), plus the control-minus-lift CE and uncertainty. The test needs the wide checkpoint. A trimmed static checkpoint lacks the wide head.

### AttnRes pilot · Does learned mixing change the opportunity?

Pair additive, Full and Block6 on the four static shapes in `attnres_pilot` and on width-only and joint training at 2.5B. The small joint arm is an exploratory exception to the 20B gate. This is 18 trajectories before reuse per seed. Keep the shared objective, tokens, data order, initialization and schedule matched.

First compare equal shapes for CE, throughput, peak memory, source weights and layer utility. Then compare **equal total cost** using each family’s own FLOPs. A sparse pilot cannot establish a static frontier or recovery fraction. Extend promising residual families through their own E0 and E1 before making those claims. Separate the AttnRes effect at fixed training arm from the effect of adding depth exits within each residual family.

### E3 · Can one model recover the opportunity?

For settings supported by E0–E2, train width-only, depth-only and joint arms with identical label-only CE, no membership gradient scaling, common triangular structure and shared projection. Use the [loss reduction and single-pass contract](../../custom_models/prefix_lm/README.md). Repeat within the selected AttnRes families. Compare the three discrete frontiers and the interpolated curves wherever their cost supports overlap.

Let `Q*(C)` denote the best joint loss at matched cost. Report `W(k)−Q*(C)` and the fraction `[W(k)−Q*(C)]/D(k)` only when `D` is positive beyond noise. Leave the fraction unclipped. Also report the joint-minus-width loss at **every** `(k,12)` including `(12,12)`. Compare `Jd(d)=L_depth(12,d)−I(12,d)` with `Jw` where costs overlap.

Use seed 42 for screening and paired seeds 43 and 44 for confirmations. Show seed-level differences and paired document-bootstrap intervals on identical held-out examples. Recompute the winning depth inside each resample. Keep seed spread separate from document uncertainty. Proposed H3 decision thresholds for validation are recovery of at least half of a significant opportunity and at most 0.01 nat/token regression at each full-depth exit. Freeze these provisional margins before the main runs. Treat wide or conflicting intervals as inconclusive.

### E4 · Select deployable exits

Use the 20B validation results. Discard an exit if another has equal or lower cost and CE with at least one strict improvement. Build separate fronts for total FLOPs and measured latency. Select up to four points per frontier, retaining its endpoints and spacing the others in log cost. Retain fewer if the frontier is smaller. Publish the actual `(k,d)` pairs, lock selection, then report test CE. Interpolated points are analysis aids only.

## Measurement and follow-ups

- Save one record per `run, seed, checkpoint, split, k, d` with config hash, residual variant, objective, valid targets, summed NLL, CE, cost columns from [forward.tsv](tables/forward.tsv), GPU model, dtype, kernel path, timing, throughput and peak memory. Record physical and active parameter counts separately. Keep train and validation loss streams distinct.
- Time one fixed exit per call. Use a common GPU, kernels, precision and prompt set. Warm up, synchronize, then time repeated batch-1 cached decode at 1,024 attended positions including the current token. Reset the cache between trials. Report median and p95, plus throughput at a common larger batch that fits every shape. Report prefill separately. Never use the shared-pass time as single-exit latency.
- For §6.8, track paired per-token NLL changes for `3→6→9→12` at fixed width, fractions above a predeclared threshold and overlap across depth increments. Report an oracle upper bound separately from any causal policy. Investigate fixed width weights before learned token-dependent weighting.
- Test adjacent-depth distillation on plain GPT-2 first. If helpful, ablate depth and width teachers one axis at a time. Keep label-only E3 as the control. Defer dynamic per-token exits, missing-KV policies, 1B instruction tuning, downstream tasks and serving goodput to a separate stage.
