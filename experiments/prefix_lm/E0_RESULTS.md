# E0 · 20B validation results

Mean negative log-likelihood in nats per token on 33,521,664 validation targets. Lower is better. Each cell represents one independent model at seed 45. A dash marks an unfinished run.

| Width | 3 layers | 6 layers | 9 layers | 12 layers |
|---:|---:|---:|---:|---:|
| 64 | 4.65232 | 4.47529 | 4.39654 | 4.32948 |
| 128 | 4.27400 | 4.12104 | 4.02543 | 3.96440 |
| 192 | 4.07606 | 3.90178 | 3.81335 | 3.74892 |
| 256 | 3.92981 | 3.76831 | 3.68606 | 3.61738 |
| 320 | 3.82651 | 3.67223 | 3.58068 | 3.52258 |
| 384 | 3.75587 | 3.58961 | 3.49873 | 3.44694 |
| 448 | — | — | — | — |
| 512 | — | — | — | — |
| 576 | — | — | — | — |
| 640 | — | — | — | — |
| 704 | — | — | — | — |
| 768 | — | — | — | — |

We selected the learning rate, weight decay and initialization at width 64 and depth 6. With decay and initialization fixed, we swept the other depths around $\eta_6\sqrt{6/L}$. The chosen rates also beat both lower rates tested at 20B tokens at width 64.

| Depth | 3 | 6 | 9 | 12 |
|---|---:|---:|---:|---:|
| Base peak LR | 0.011314 | 0.011314 | 0.009238 | 0.011314 |

We kept each depth’s base LR across widths. At width 384 and depth 6, LR 0.016 scored 0.005865 nats better in the 2.5B check. The grid measures a consistent [transfer rule](README.md#training) across shapes.
