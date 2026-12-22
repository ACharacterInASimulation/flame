# Does CompleteP transfer the three-layer learning rate?

**Scope.** This compared two rates at width 384 and depths 3 and 6 on a 1B schedule. The [new protocol](width_tuning/README.md) distinguishes a two-rate comparison from a search for an optimum and records [each trial's limitations](width_tuning/previous_runs.tsv).

[Per-run results](depth_tuning.tsv) · [Earlier tuning](DEPTH_TUNING.md) · [Training code](tune_depth.py) · [Paired comparisons](compare_trials.py)

**Use CompleteP with a peak LR of 0.0041 for the six-layer, six-head model at 1B tokens.** The rate with the lower mean loss at three layers gave the lowest six-layer validation loss for both seeds when paired with CompleteP. At 0.0041, scaling reduced mean perplexity from 49.01 to 48.72. At 0.0037, it raised mean perplexity from 49.02 to 49.12.

All 12 runs used the same token budget. The table gives mean validation cross-entropy (CE) across seeds 43 and 44. Lower is better. A negative final column favors 0.0041.

| Model | CE at 0.0037 | CE at 0.0041 | CE at 0.0041 minus CE at 0.0037 |
|---|---:|---:|---:|
| 3 layers, shared baseline | 4.01332 | **4.00626** | −0.00706 |
| 6 layers, ordinary pre-LN | 3.89226 | **3.89202** | −0.00024 |
| 6 layers, CompleteP pre-LN | 3.89431 | **3.88615** | −0.00817 |

![At 0.0041, CompleteP helped both seeds. At 0.0037, it helped only seed 43. Both CompleteP runs preferred 0.0041 at six layers.](one_billion.svg)

## Did scaling help at six layers?

At **0.0041**, CompleteP cut mean CE by 0.00587 nat per target, equivalent to 0.59% lower perplexity. At **0.0037**, the larger regression on seed 44 outweighed the gain on seed 43. The table uses ordinary pre-LN minus CompleteP, so positive differences favor scaling.

| Peak LR | Seed | Ordinary pre-LN CE | CompleteP CE | Gain from scaling | Paired 95% validation interval |
|---|---|---:|---:|---:|---:|
| 0.0037 | 43 | 3.89717 | **3.89561** | +0.00156 | [+0.00117, +0.00195] |
| 0.0037 | 44 | **3.88735** | 3.89302 | −0.00567 | [−0.00601, −0.00533] |
| 0.0037 | Mean | **3.89226** | 3.89431 | −0.00206 | [−0.00231, −0.00180] |
| 0.0041 | 43 | 3.89035 | **3.88604** | +0.00431 | [+0.00393, +0.00471] |
| 0.0041 | 44 | 3.89369 | **3.88626** | +0.00743 | [+0.00704, +0.00781] |
| 0.0041 | Mean | 3.89202 | **3.88615** | +0.00587 | [+0.00560, +0.00615] |

**The three-layer choice transferred in this comparison.** At six layers, switching from 0.0037 to 0.0041 with CompleteP reduced CE by 0.00958 for seed 43 and 0.00676 for seed 44. Ordinary pre-LN showed a much smaller mean change and opposite preferences across seeds. Its mean also favored 0.0041, so this experiment cannot establish that scaling was necessary for transfer. The result covers two rates, a fixed width and one supervised exit. Further training at 9 or 12 layers, changes in width, AttnRes and the [2.5B pilot](PILOT.md) each need their own checks.

## Which peak learning rate worked at three layers?

**0.0041 had the lower mean CE at 1B tokens.** It reduced perplexity by 0.70% relative to 0.0037. The two seeds still disagree, just as they did at [300M](DEPTH_TUNING.md#300m-token-confirmation). The advantage comes mostly from seed 44. At three layers the CompleteP multiplier equals one, so each run also serves as its ordinary pre-LN control.

| Training seed | CE at 0.0037 | CE at 0.0041 | CE at 0.0041 minus CE at 0.0037 | Paired 95% validation interval |
|---|---:|---:|---:|---:|
| 43 | **4.00801** | 4.00942 | +0.00141 | [+0.00100, +0.00178] |
| 44 | 4.01863 | **4.00310** | −0.01553 | [−0.01593, −0.01514] |
| Mean | 4.01332 | **4.00626** | −0.00706 | [−0.00736, −0.00680] |

## How the comparison works

Every run starts from scratch on [packed FineWeb-Edu](PILOT.md#packed-data-and-held-out-scoring). One A100 trains one physical model with one supervised exit. The models have six heads, 384 hidden channels and 1,536 FFN channels. The three-layer model has 22,804,224 parameters and the six-layer model has 25,915,776. Tied embeddings count once.

- **Training.** Each run uses 3,815 updates of 262,144 inputs, giving 1,000,079,360 input tokens and 999,102,720 next-token targets. Each update accumulates 64 microbatches of four 1,024-token sequences. The [optimizer recipe](DEPTH_TUNING.md#measurement) uses 200 warmup steps here and a 10% linear cooldown.
- **Pairing.** The two rates share an initialization and a training order for each seed and depth. Plain and scaled runs use the same initial tensors. The training data fingerprints match within each seed across depths. A seed change affects initialization and training order together.
- **Scoring.** Each model scores the same 29,331,456 targets in the 28,672 validation windows used at 300M. These windows exclude the short LR screen. The final test range stays locked. CE is in nats per target. Aggregate perplexity is the exponential of mean CE.
- **Uncertainty.** The [paired block bootstrap](DEPTH_TUNING.md#measurement) resamples the same 128 validation blocks for both seeds in each of 2,000 draws. Intervals quantify sensitivity to validation sampling for these trained models. Seed-to-seed variation is visible in the individual rows. Two seeds and two rates cannot establish an optimal learning rate.

## Checking the implementation

This experiment isolates the [CompleteP depth rules](https://arxiv.org/pdf/2505.01618#page=4) with α = 1 and width held fixed. It keeps the Prefix-LM architecture, tied head and existing weight decay policy. The three-layer base sets the peak LR. The [model](../../custom_models/prefix_lm/README.md#completep-across-depth) multiplies each attention and MLP branch by `3 / physical_depth`. It scales AdamW epsilon inside those blocks by the same factor. Embeddings and the final norm keep epsilon `1e-8`. The peak LR stays fixed when changing depth.

The [reference test](../../tests/test_prefix_lm.py) compares the loss and every parameter gradient against the explicit scaled recurrence at 3, 6, 9 and 12 layers. It also checks the three-layer exit of each model. With the six-head config and both training seeds, switching CompleteP on preserved all initial weights. A fixed-input CPU check gave identical losses and gradients at three layers and different ones at six layers.

The saved optimizer and scheduler states at update 3,584 confirm the settings across all 12 runs. Each six-layer CompleteP optimizer used `5e-9` for 72 block tensors and `1e-8` for the other four. All 76 tensors in each ordinary six-layer optimizer used `1e-8`. The LR schedules matched across groups and controls at the same peak LR.

All 12 final Hugging Face models reloaded with tied weights and reproduced their recorded CE exactly on the first, middle and last validation batches. On those 36 batches the largest absolute difference between the fused CE and ordinary PyTorch cross-entropy was below 0.000001 nat per target.

## Reproduction

From the repository root, use a fresh output directory for each configuration. Here is one six-layer run.

```bash
python -m experiments.prefix_lm.tune_depth \
  --data ../yoco-flame/datasets/fineweb_edu_50b_gpt2 \
  --output exp/prefix_lm/replay/completep-d6-s43-lr41 \
  --width 6 --depth 6 --residual completep --lr 0.0041 --seed 43 \
  --steps 3815 --confirm --checkpoint-interval 256 --save-final
```

Repeat at both peak LRs (0.0037 and 0.0041) and seeds (43 and 44). At depth six run both `--residual completep` and `--residual add`. At depth three run only `--residual completep` for the shared baseline. Give each run a separate output directory. Each `resume.pt` contains the most recent periodic training state. Add `--resume` to continue an interrupted run with the original arguments. The endpoint weights are in `model.safetensors`. Use `result.json` for aggregate metrics and `val_ce.npy` for the per-batch losses.

Compare the original six-layer checkpoints at the same LR with ordinary pre-LN first. A positive difference favors CompleteP.

```bash
root=exp/prefix_lm/depth_tuning/one_billion
python -m experiments.prefix_lm.compare_trials --completep \
  --pair "$root/add-d6-s43-lr41" "$root/completep-d6-s43-lr41" \
  --pair "$root/add-d6-s44-lr41" "$root/completep-d6-s44-lr41"
```

To compare peak LRs, omit `--completep` and pair `lr41` first with `lr37` second at matching depth, residual type and seed. A positive difference then favors 0.0037.
