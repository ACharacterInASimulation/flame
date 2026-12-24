# E0 compute accounting

Run `python -m benchmarks.prefix_lm.costs` to generate `tables/forward.tsv` and `tables/matches.tsv`. The second table brackets each 12-layer budget between two widths at a smaller depth. `NA` means the grid cannot bracket that budget.

For width $H=64k$, depth $L$, context $N=1024$ and vocabulary $V=50{,}257$, count one multiply-add as two FLOPs.

| Component | Useful forward FLOPs per input token |
|---|---:|
| Triangular projections | $24 L \cdot 64^2 \cdot k(k+1)/2$ |
| Causal attention | $2 L N H$ |
| Tied LM head | $2 H V$ |

Body FLOPs include projections and attention. Total FLOPs add the full head at every position. Widening by 64 channels adds 6,432,896 head FLOPs per token. Cached decoding with $N$ keys doubles the attention term.

These estimates exclude scalar operations and memory traffic. Training with dense masked GEMMs also multiplies zero tiles. RoPE has no learned position table, and the tied embedding counts once in the parameter total.
