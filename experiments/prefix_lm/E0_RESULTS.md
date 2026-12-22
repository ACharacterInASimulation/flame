# E0 · Width-64 sweep results

[Search protocol](README.md#search) · Pre-LN with RoPE · Seed 45 · 2,500,067,328 input tokens per trial

## Selected configurations

Select the lowest validation cross-entropy (CE) after cooldown across all eligible trials at each depth. Report CE in nats per token and perplexity (PPL) as $e^{\mathrm{CE}}$.

| Layers | Trial | Peak LR | Weight decay | Hidden std | CE ↓ | PPL ↓ |
|---:|:---|---:|---:|---:|---:|---:|
| 6 | — | — | — | — | — | — |
| 3 | — | — | — | — | — | — |
| 9 | — | — | — | — | — | — |
| 12 | — | — | — | — | — | — |

Use `validation_ce` from each trial’s `result.json` at step 9,537 and the final selection from `best.json`. Trial IDs are local to each depth. A dash (—) marks an unfilled cell. Use `N/A` for unused trials and `EX` for exclusions.

## Stage A · Learning rate and weight decay

Each depth column records validation CE. At six layers, $\eta_c=0.001$ and $\sigma_c=0.02$. For each remaining depth $L$, use $\eta_c=\eta_6^*\sqrt{6/L}$ and $\sigma_c=\sigma_6^*$ from the final six-layer selection. The middle decay is $\sqrt{0.001}$, rounded below.

| Trial | LR / $\eta_c$ | LR at 6 layers | Weight decay | 6 layers | 3 layers | 9 layers | 12 layers |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A01 | 0.125 | 0.000125 | 0.010000 | — | — | — | — |
| A02 | 0.125 | 0.000125 | 0.031623 | — | — | — | — |
| A03 | 0.125 | 0.000125 | 0.100000 | — | — | — | — |
| A04 | 0.25 | 0.000250 | 0.010000 | — | — | — | — |
| A05 | 0.25 | 0.000250 | 0.031623 | — | — | — | — |
| A06 | 0.25 | 0.000250 | 0.100000 | — | — | — | — |
| A07 | 0.5 | 0.000500 | 0.010000 | — | — | — | — |
| A08 | 0.5 | 0.000500 | 0.031623 | — | — | — | — |
| A09 | 0.5 | 0.000500 | 0.100000 | — | — | — | — |
| A10 | 1 | 0.001000 | 0.010000 | — | — | — | — |
| A11 | 1 | 0.001000 | 0.031623 | — | — | — | — |
| A12 | 1 | 0.001000 | 0.100000 | — | — | — | — |
| A13 | 2 | 0.002000 | 0.010000 | — | — | — | — |
| A14 | 2 | 0.002000 | 0.031623 | — | — | — | — |
| A15 | 2 | 0.002000 | 0.100000 | — | — | — | — |
| A16 | 4 | 0.004000 | 0.010000 | — | — | — | — |
| A17 | 4 | 0.004000 | 0.031623 | — | — | — | — |
| A18 | 4 | 0.004000 | 0.100000 | — | — | — | — |
| A19 | 8 | 0.008000 | 0.010000 | — | — | — | — |
| A20 | 8 | 0.008000 | 0.031623 | — | — | — | — |
| A21 | 8 | 0.008000 | 0.100000 | — | — | — | — |

## Stage B · Hidden weight initialization

At the winning Stage A decay, take the winning LR and up to two nearest eligible rates in log space. List them in ascending order. Enter validation CE for each initialization, reusing the center score from the corresponding Stage A trial. The four new IDs run left to right around the center column.

| Layers | New trials | A trial | Peak LR | $\sigma_c/2$ | $\sigma_c/\sqrt{2}$ | $\sigma_c$ (A) | $\sqrt{2}\sigma_c$ | $2\sigma_c$ |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 6 | B01–B04 | — | — | — | — | — | — | — |
| 6 | B05–B08 | — | — | — | — | — | — | — |
| 6 | B09–B12 | — | — | — | — | — | — | — |
| 3 | B01–B04 | — | — | — | — | — | — | — |
| 3 | B05–B08 | — | — | — | — | — | — | — |
| 3 | B09–B12 | — | — | — | — | — | — | — |
| 9 | B01–B04 | — | — | — | — | — | — | — |
| 9 | B05–B08 | — | — | — | — | — | — | — |
| 9 | B09–B12 | — | — | — | — | — | — | — |
| 12 | B01–B04 | — | — | — | — | — | — | — |
| 12 | B05–B08 | — | — | — | — | — | — | — |
| 12 | B09–B12 | — | — | — | — | — | — | — |

## Stage C · Weight decay confirmation

If the best hidden standard deviation changed in Stage B, evaluate the other two decays in ascending order at the winning LR and standard deviation. Otherwise, mark the row `N/A`.

| Layers | Peak LR | Hidden std | C01 decay | C01 CE ↓ | C02 decay | C02 CE ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | — | — | — | — | — | — |
| 3 | — | — | — | — | — | — |
| 9 | — | — | — | — | — | — |
| 12 | — | — | — | — | — | — |

## Exclusions

| Layers | Trial | Reason recorded in `exclude.txt` |
|---:|:---|:---|
| — | — | — |
