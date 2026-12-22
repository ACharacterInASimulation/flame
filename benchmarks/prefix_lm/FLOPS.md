# Counting FLOPs for Prefix-LM

[Calculator](costs.py) · [Architecture](../../custom_models/prefix_lm/README.md)

Run `python -m benchmarks.prefix_lm.costs` from the repository root to generate the per-exit and training tables in `benchmarks/prefix_lm/tables/`. Open the generated `README.md` for a summary. Use `--check` to verify local copies after changing the model configuration.

**Primary metric.** Useful forward matrix FLOPs per input token, including a full-vocabulary prediction at the chosen exit. One multiply-add is two FLOPs. The reference is §6.2 and Table 12 of the supplied draft. All counts are analytic. The primary tables exclude elementwise activations, norm statistics, bias, residual additions, softmax, loss, logit scans, embedding lookups, communication and memory traffic. A separate column estimates the change in scalar work from AttnRes.

## One fixed exit

With `k` heads, `d` layers, `B=64`, `H=Bk`, `T=k(k+1)/2` allowed block pairs, `N=1024` context tokens and `V=50257` vocabulary entries, the accounting is

| Component | FLOPs per token | Derivation |
|---|---:|---|
| Projections | `2 × 12dTB²` | Four attention maps and two MLP maps with 4× expansion, each scaled by its lower triangle |
| Causal token attention | `2dNH` | QK and AV use about half the square of token pairs in causal prefill |
| AttnRes | `4HS` | `2HS` for query scores and `2HS` for value aggregation, with `S` defined below |
| Body | `2 × 12dTB² + 2dNH + 4HS` | Includes the residual reader at the exit |
| Classifier | `2HV` | All vocabulary entries, even when tied to embeddings |
| **Total** | `body + 2HV` | Used for E0, E1, E3 and E4 |

The exact causal average including the diagonal uses `2d(N+1)H`. The draft uses `2dNH`, so the difference is `2dH`. A **cached decode step attending to N keys** uses `4dNH` instead, since the current query reads all those keys. `forward.tsv` gives this alternative in `decode_flops`. A dense masked implementation at the active width replaces the projection term with `24dH²`, shown in `dense_masked_flops`. A full-size padded implementation may spend even more. The [Flame MFU helper](../../flame/tools/utils.py) uses the [Prefix-LM configuration](../../custom_models/prefix_lm/config_prefix_lm.py) to charge three times the useful shared forward FLOPs. The PyTorch fallback multiplies zero tiles too, so use measured throughput to compare kernels.

The [widest-only training configs](../../custom_models/prefix_lm/README.md#train-only-the-widest-exit) select `triangular_backend="cublas"`. Their checkpoints have 78 trainable block pairs per projection. Full-width training executes dense GEMMs over 144 pairs, including 66 zero blocks. The classifier pads its temporary vocabulary dimension to 50,304 and masks the extra logits. For this backend the useful FLOPs reported by Flame can understate executed matrix work. The packed inference path still skips the upper triangle.

## Counting depth reads

Let `m` be the number of completed attention or MLP sublayers. A reader sees `s(m) = 1 + ceil(m/G)` sources, counting the embedding and all completed or partial groups of `G` raw contributions. `G=1` is Full and `G=6` is Block6. The first sublayer takes its single input directly. Internal readers run after `m=1…2d−1`, followed by a final output reader after `m=2d`. Thus `S = Σ_{m=1}^{2d} s(m)`. Additive residuals have `S=0`.

| Depth | Reads | Full S = d(2d+3) | Block6 S | Full peak sources | Block6 peak sources |
|---:|---:|---:|---:|---:|---:|
| 3 | 6 | 27 | 12 | 7 | 2 |
| 6 | 12 | 90 | 30 | 13 | 3 |
| 9 | 18 | 189 | 54 | 19 | 4 |
| 12 | 24 | 324 | 84 | 25 | 5 |

Each of `k` width blocks contributes **one** 64-channel score increment per source. Prefix sums reuse those increments. Computing each prefix dot from scratch would cost `2BTS` for scoring alone. The planned scan costs `2BkS` in dot products plus scalar additions. The weighted value for block `r` only needs its own 64 channels.

**Worked full-size exit.** For `k=d=12`, the baseline is `92,012,544 + 18,874,368 + 77,194,752 = 188,081,664`. Full adds `4 × 768 × 324 = 995,328` (0.529%) and Block6 adds `4 × 768 × 84 = 258,048` (0.137%). These percentages describe the change in matrix FLOPs. Small reductions, launches and source traffic need latency measurements.

### Scalar sensitivity

`attnres_net_ops` estimates the whole change relative to additive residuals under an explicit, uncached implementation. It **includes** the score and mix multiplications. To apply it, add it to the additive total once. For `R=2d` reads and `C=ceil(2d/G)` groups,

```text
net_ops = 4HS + S × [2H + 2(k−1) + 4k] + k × (4S−R) − CH
```

- Per source, `2H` counts squared-norm accumulation, `2(k−1)` scans both block dots and squares, and `4k` scales by inverse prefix length, adds epsilon, takes reciprocal square root and scales the dot.
- A source softmax of length `s` costs `4s−1` with max subtraction, exponential, sum and division. Comparisons are excluded. Exp and reciprocal square root each count as one operation, without implying equal runtime.
- Group sums use `(2d−C)H` additions, replacing `2dH` baseline additions. Reusing normalized source statistics would lower this estimate.

At `(12,12)` the net change is 1,512,504 operations for Full or 393,624 for Block6. This sensitivity is separate from the draft-compatible tables.

## Weights and state

- Non-embedding active parameters equal `12dTB² + (13d+2)H + query_params`. Each layer adds `9H` projection biases and `4H` affine LN terms, and final LN adds `2H`. Keys use parameter-free RMS normalization. Both AttnRes variants have `2dH` active query parameters. Additive has none.
- The tied word and position embeddings contribute `(V+1024)H` active entries separately. Full storage may include inactive widths and masked weights.
- BF16 KV bytes per token equal `2 × d × H × 2` for K and V. At `(12,12)` this is 36 KiB. `peak_source_elements` is the largest live source list per current token, excluding temporary buffers and gradients. At full size that is 37.5 KiB for Full or 7.5 KiB for Block6 at BF16. These are transient, separate from historical KV.

## One pass over several exits

A width sweep costs one backbone and one cumulative projection per selected depth. For a set of depths `D` ending at `d`, add `Σ_{e∈D, e<d} s(2e)` extra source visits for the read-only intermediate exits. With four depths, Full reaches `324+7+13+19=363` visits and Block6 reaches `84+2+3+4=93`. No new query parameters are needed.

The generated `shared_pass.tsv` table charges `2HV × |D|` for head matrix products. At full size that term alone grows from 77.195M to 308.779M. Depth-only and joint have equal matrix cost. Joint also performs `4 × 11 × V` logit additions and 48 CE evaluations per supervised token versus four CE evaluations for depth-only. The training estimate of three times forward matrix work is a planning approximation, excluding optimizer updates, checkpoint recomputation and the extra scalar work. A run’s GPU-hours must come from measured throughput.

The [streaming CE kernel](../../custom_models/prefix_lm/fused_classifier.py) trades additional matrix work for less memory traffic. It reconstructs the widest logits and then subtracts individual blocks to recover earlier prefixes while accumulating gradients. This adds up to two extra classifier projections per supervised depth. Flame's MFU estimate continues to count useful model work at three times forward FLOPs. The extra products affect elapsed training time and leave the inference tables unchanged.
