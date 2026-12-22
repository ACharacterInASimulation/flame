# Depth-adaptive Prefix-LM with Attention Residuals

**GPT-2 small · FineWeb-Edu 100BT**

[Current E0 sweep at width 64](width_tuning/E0.md) · [GPU pool](width_tuning/run_w64_pool.sh) · [Depth-6 launcher](width_tuning/run_w64_d6.sh) · [Compiled gradient audit](width_tuning/e0_audit.tsv)

[Per-width LR research and proposed sweeps](width_tuning/README.md) · [Initialization diagnostics](width_tuning/initialization.tsv) · [Scope and limitations of prior trials](width_tuning/previous_runs.tsv)

[Numerical audit of the 48 shapes, attention gradients and precision choices](NUMERICAL_AUDIT.md) · [36 completed checkpoint comparisons](numerics/endpoints.tsv)

The question is whether one model can offer better loss at a fixed inference budget by spending some of its depth on width. A second experiment asks whether learned mixing across layers changes that trade-off. All 48 exits use the same token history and causal mask. An exit stays fixed for the request.

**[48 independent models](INDIVIDUAL.md)** · [Parameters, FLOPs and selected settings](individual_models.tsv). The seed-42 grid uses CompleteP pre-LN with base depth 3, peak LR 0.0037 and separate cooldowns at 2.5B and 5B. [Eight calibration runs](INDIVIDUAL.md#first-eight-runs) supplied three matching models.

[LR transfer across widths and AdamW](WIDTH_TRANSFER.md) · [LR sweeps](DEPTH_TUNING.md) · [1B CompleteP comparison](ONE_BILLION.md) · [2.5B pilot plan](PILOT.md) · [Run list](pilot.tsv) · [Training and inference guide](../../custom_models/prefix_lm/README.md) · [Experiment protocol](PROTOCOL.md) · [FLOP tables](tables/README.md) · [Counting conventions](FLOPS.md)

## Example costs for fixed exits

| Fixed exit | Hidden size | Additive | Full AttnRes | Block AttnRes | KV KiB/token |
|---|---:|---:|---:|---:|---:|
| 1 head, 12 layers | 64 | 9.185 | 9.268 | 9.207 | 3 |
| 3 heads, 3 layers | 192 | 22.248 | 22.269 | 22.257 | 2.25 |
| 6 heads, 12 layers | 384 | 72.807 | 73.305 | 72.936 | 18 |
| 12 heads, 12 layers | 768 | 188.082 | 189.077 | 188.340 | 36 |

Values are estimated MFLOPs per token including the vocabulary projection, following the draft’s 1,024-token causal convention. **The head matters more than the extra depth mixing in this grid.** At one head and 12 layers, the classifier alone costs 6.433M. Three heads at three layers come close on body work (2.949M versus 2.753M), yet the total increases by 142%. Match on total FLOPs first. The tables contain estimates. The [short tuning runs](DEPTH_TUNING.md) report validation losses separately.

## What exists

| File | Use |
|---|---|
| [Widest pre-LN](../../configs/prefix_lm/gpt2_small_widest_preln.json) · [Widest Full AttnRes](../../configs/prefix_lm/gpt2_small_widest_attnres.json) | One exit at width 12 and layer 12 for the [dense GPT comparison](#widest-exit-against-dense-gpt) |
| [gpt2_small_preln.json](../../configs/prefix_lm/gpt2_small_preln.json) · [preln.toml](../../configs/prefix_lm/preln.toml) | Paper baseline with all 12 widths, final depth, hierarchical self-distillation and membership-normalized gradients |
| [gpt2_small.json](../../configs/prefix_lm/gpt2_small.json) | Hugging Face config for joint Full AttnRes, including 12 query slices of 64 channels per read |
| [train.toml](../../configs/prefix_lm/train.toml) | Flame job template with the data split, optimizer, schedule and checkpoint settings |
| [study.json](../../configs/prefix_lm/study.json) | Experiment arms, residual overrides, token budgets, controls and selection rules |
| [costs.py](costs.py) | Standalone analytic calculator for the grid, shared passes and interpolation brackets |
| [forward.tsv](tables/forward.tsv) · [matches.tsv](tables/matches.tsv) · [shared_pass.tsv](tables/shared_pass.tsv) | Machine-readable costs and comparison points |

The calculator and its [reference tests](../../tests/test_prefix_lm_costs.py) use the Python standard library. Run both checks from the repository root.

```bash
python3 experiments/prefix_lm/costs.py --check
python3 -m unittest discover -s tests -p test_prefix_lm_costs.py -v
```

To regenerate after changing the design, run `python3 experiments/prefix_lm/costs.py`.

## Compare training speed

[External FlashAttention and SDPA on A100](FLASH_ATTENTION.md) covers the new kernel selection, packed documents and a replay of the failed width-64 checkpoint. The older measurements below used `--attention-backend sdpa`.

### Widest exit against dense GPT

The [single-exit benchmark](benchmark_widest.py) trains only width 12 at layer 12, with one ordinary next-token loss. Full AttnRes keeps the embedding and all 24 individual attention and MLP outputs. The [training guide](../../custom_models/prefix_lm/README.md#train-only-the-widest-exit) shows how to use these configs in Flame.

The main control is a dense 12-layer GPT with 640 hidden channels, 10 heads and a 2,144-channel FFN. This matches both packed parameter counts within 0.025%. The second control holds width at 768 and FFN size at 3,072. Its dense matrices have 144 block pairs per projection, compared with 78 trainable pairs for Prefix-LM. Both controls use ordinary pre-LN, 64 channels per head, causal SDPA, learned positions, tanh GELU, no dropout and a tied classifier.

```bash
python -m experiments.prefix_lm.benchmark_widest --warmup 10 --steps 50 \
  --packed-bin /path/to/gpt2-packed-data --reference
python -m experiments.prefix_lm.benchmark_widest --warmup 10 --steps 50 \
  --packed-bin /path/to/gpt2-packed-data --cuda-graph --profile
```

Omit `--packed-bin` for synthetic data. The measured batches came from the training split of a GPT-2-tokenized FineWeb-Edu binary dataset, with Flame's packed reader seeded at 42. The benchmark preloads the same sequence of batches for every model. It times the device buffer copy, gradient clearing, forward pass, shifted loss, backward pass, gradient clipping at 1.0 and fused AdamW update. All models use the same aligned vocabulary projection and FLA cross-entropy. Loading, compilation and distributed communication are excluded.

One NVIDIA A100 SXM4 40 GB, PyTorch 2.15.0+cu132, Triton 3.9.0, compiled blocks and BF16 autocast. Each update uses four sequences of 1,024 tokens, giving 4,096 input tokens and 4,092 targets. The table gives medians across three runs, each with ten warmups and 50 timed updates. The throughput gap is relative to the parameter-matched GPT.

| Training model | Parameters | ms/update | Input tokens/s | Gap | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| Matched dense GPT | 85,508,608 | 23.25 | 176,177 | — | 2.545 |
| Same-width dense GPT-2 | 124,439,808 | 28.53 | 143,577 | 18.5% | 3.340 |
| Widest pre-LN | 85,511,424 | 27.81 | 147,290 | 16.4% | 2.973 |
| Widest Full AttnRes | 85,529,856 | 39.72 | 103,134 | 41.5% | 3.291 |

The two `--reference` runs used direct packed projections, PyTorch hierarchical LayerNorm and, for Full AttnRes, the stacked PyTorch depth mixer. The classifier and loss were identical to the optimized runs. Median rates rose from 131,476 to 147,290 tokens/s for pre-LN and from 48,257 to 103,134 for Full AttnRes (**2.14×**). Full AttnRes peak allocation fell from 7.117 to 3.291 GiB. Pre-LN achieved 102.6% of same-width GPT-2 throughput, and Full AttnRes achieved 71.8%.

**CUDA Graph replay** is an optional benchmark mode. It captures the whole update, then feeds a different batch to each replay. One run gave 190,830 tokens/s for matched GPT, 150,872 for same-width GPT-2, 155,231 for pre-LN and 113,468 for Full AttnRes. The corresponding gaps to matched GPT were 18.7% for pre-LN and 40.5% for Full AttnRes. Flame's normal training loop does not capture the entire update.

The remaining cost is visible in a separate GPU profile averaging five replays. Full AttnRes spent 3.38 ms in the 24 fused forward reads and 6.31 ms in their backward kernels. Each token visits 324 source vectors across the 24 reads. The widest training backend also multiplies the zero upper triangle to use cuBLAS. The [useful FLOP counts](FLOPS.md) omit that work and memory traffic.

Both configs also completed ten updates in Flame on two A100s using packed data, four sequences per GPU and one accumulation step. Median logged throughput per GPU across both ranks on steps 6–10 was 110,811 tokens/s for pre-LN and 77,564 for Full AttnRes. These short checks verify execution. Assess model quality separately on held-out data.

### Twelve-width training

Run the [benchmark](benchmark.py) from the repository root on a BF16 CUDA device.

```bash
python -m experiments.prefix_lm.benchmark --compile --optimizer-step --warmup 3
```

This measures ten steps after warmup, with four sequences of 1,024 tokens. All modes use the same synthetic tokens, shared initial weights, 12 widths, final depth, HSD and membership-normalized gradients. The table reports median time, input tokens per second and peak allocated GPU memory. The command includes gradient clipping and a fused AdamW update. Data loading and distributed synchronization are excluded.

To isolate a change, use `--mode add` and vary one option at a time. Omit `--compile` for eager execution, add `--torch-linear` for the temporary dense masked projection, or pass `--loss-chunk-tokens 128` for smaller loss tiles. `--torch-loss` selects the PyTorch loss. See the [kernel and storage notes](../../custom_models/prefix_lm/README.md#how-the-triangular-projection-runs).

### 48-exit classifier

This section records the earlier classifier experiment with the original residual and normalization implementations. The one-exit comparison above uses a different objective. The new residual and normalization kernels are also available with the joint objective.

Use `--joint` for hard-label cross-entropy at widths 1–12 and depths 3, 6, 9 and 12. The [joint model](../../configs/prefix_lm/gpt2_small.json) defaults to the [streaming scan](../../custom_models/prefix_lm/README.md#classifier-for-48-exits). The parallel variant processes pairs of widths with batched dots and a prefix sum. Both variants use the same backward kernel. The original batched matrix multiply (BMM) remains available as a control.

Run the following commands on one GPU. Use `--loss-chunk-tokens 512` to repeat either comparison at the previous chunk size.

```bash
python -m experiments.prefix_lm.benchmark --joint --readout-only \
  --classifier-backend all --warmup 5 --steps 20
python -m experiments.prefix_lm.benchmark --joint --compile --optimizer-step \
  --classifier-backend all --warmup 5 --steps 20
python -m experiments.prefix_lm.benchmark --joint --compile --optimizer-step \
  --classifier-backend bmm --loss-chunk-tokens 512 --warmup 5 --steps 20
```

Measurements below used one A100 SXM4 40 GB, PyTorch 2.15.0+cu132, Triton 3.9.0, BF16 and four 1,024-token sequences. Times are medians over 20 measured steps after five warmups. Each sequence has 1,023 next-token targets. The isolated measurement includes classifier forward, loss and backward. Extra memory excludes the preallocated inputs and weights and includes their gradients.

| Classifier | Token chunk | Median ms | Extra peak GiB |
|---|---:|---:|---:|
| BMM | 512 | 145.0 | 0.968 |
| Streaming | 512 | 113.7 | 0.414 |
| Parallel | 512 | 120.0 | 0.414 |
| BMM | 1,024 | 135.7 | 1.546 |
| **Streaming** | **1,024** | **103.5** | **0.510** |
| Parallel | 1,024 | 109.8 | 0.510 |

The streaming implementation at 1,024 targets reduced classifier time by 24% and extra peak allocation by 67% relative to BMM at the same chunk size. The parallel scan took 6% longer than streaming on this GPU. Use `classifier_backend="parallel"` to benchmark that trade-off on other hardware.

The compiled training comparison includes the entire model, gradient clipping and fused AdamW. Rates count input tokens per second. The first rate uses the previous settings. The other three use identical 1,024-target chunks.

| Residual mode | BMM 512 | BMM 1,024 | Parallel 1,024 | Streaming 1,024 | Gain over BMM 512 | Peak GiB, previous → current |
|---|---:|---:|---:|---:|---:|---:|
| Additive pre-LN | 23,933 | 25,242 | 29,786 | **31,196** | +30.3% | 3.661 → 3.203 |
| Full AttnRes | 17,593 | 18,283 | 20,842 | **21,527** | +22.4% | 8.164 → 7.704 |
| Block6 AttnRes | 21,249 | 22,208 | 25,886 | **26,955** | +26.9% | 4.891 → 4.432 |

In a separate two-A100 Flame check, Full AttnRes trained for 15 updates per configuration on the same local GPT-2-tokenized FineWeb-Edu packed data. With batch size four per GPU and one accumulation step, the median across both ranks for steps 6–15 rose from 16,929 to 20,395 input tokens/s per GPU (+20.5%). Both runs logged a final training loss of 8.9816. This short run checks distributed integration. Model quality still requires held-out evaluation at the study budgets.

## Running the study

Start the [2.5B pilot](PILOT.md) by confirming the two leading [three-layer learning rates](DEPTH_TUNING.md). Then compare additive pre-LN, Block6 and Full AttnRes across all widths at layer 12 with the same next-token cross-entropy. Use the [run list](pilot.tsv) to plan the independent depth controls. The paper's pre-LN recipe uses distillation and gradient scaling, so keep it as a separate ablation. The widest-only speed comparison above scores one exit per token.

The sweep launcher and held-out frontier analysis in the [protocol](PROTOCOL.md) remain planned work. No pretrained weights or private draft are bundled.

## Sources and scope

- [Zaccone et al., *Prefix-LM*, arXiv v1](https://arxiv.org/pdf/2611.41819v1), §§3.1–3.3, Figs. 9–10 and Appendix C. The triangular maps, hierarchical normalization, cumulative classifier and width-only reference come from this work. The public version appeared after the draft’s cited [OpenReview submission](https://openreview.net/forum?id=iXcEcXVQ2F).
- *Depth adaptivity for Prefix-LM*, working draft dated 25 November 2026, supplied as `Prefix_LM_Depth_Adaptive (1).pdf`. Sections 5–6, pp. 27–35, define H1–H3, E0–E4, Table 12 and the follow-up questions.
- [Kimi Team, *Attention Residuals*](https://arxiv.org/pdf/2603.15031), §3 and Fig. 2, motivate learned depth queries, normalized keys and groups of sublayer outputs. Prefix-dependent scores, the shared exit query and six-sublayer grouping are design choices for this project.
- The integration targets [the fork at 24dea91](https://github.com/ACharacterInASimulation/flame/tree/24dea9133e2166da89a563afbdcefb7c55615646). See the [custom-model example](../../custom_models/sba/) and [training loop](../../flame/train.py).
