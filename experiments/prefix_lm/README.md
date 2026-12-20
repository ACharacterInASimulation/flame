# Depth-adaptive Prefix-LM with Attention Residuals

**Design branch · GPT-2 small · FineWeb-Edu 100BT**

The question is whether one model can offer better loss at a fixed inference budget by spending some of its depth on width. A second experiment asks whether learned mixing across layers changes that trade-off. All 48 exits use the same token history and causal mask. An exit stays fixed for the request.

[Model and file design](../../custom_models/prefix_lm/README.md) · [Experiment protocol](PROTOCOL.md) · [FLOP tables](tables/README.md) · [Counting conventions](FLOPS.md)

## What to compare first

| Fixed exit | Hidden size | Additive | Full AttnRes | Block AttnRes | KV KiB/token |
|---|---:|---:|---:|---:|---:|
| 1 head, 12 layers | 64 | 9.185 | 9.268 | 9.207 | 3 |
| 3 heads, 3 layers | 192 | 22.248 | 22.269 | 22.257 | 2.25 |
| 6 heads, 12 layers | 384 | 72.807 | 73.305 | 72.936 | 18 |
| 12 heads, 12 layers | 768 | 188.082 | 189.077 | 188.340 | 36 |

Values are estimated MFLOPs per token including the vocabulary projection, following the draft’s 1,024-token causal convention. **The head matters more than the extra depth mixing in this grid.** At one head and 12 layers, the classifier alone costs 6.433M. Three heads at three layers come close on body work (2.949M versus 2.753M), yet the total increases by 142%. Match on total FLOPs first. No loss or timing results have been measured.

## What exists

| File | Use |
|---|---|
| [gpt2_small.json](../../configs/prefix_lm/gpt2_small.json) | Proposed Hugging Face config for joint Full AttnRes, including 12 query slices of 64 channels per read |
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

The model, sweep launcher, training extensions and evaluators are specified here for future implementation. Flame cannot train `prefix_lm` yet. No pretraining artifacts or private draft are bundled.

## Implementation order

1. **Establish the invariant.** Build the additive triangular reference and shared head. Test sliced execution before optimizing. Add Full AttnRes and then grouped sources using the same test harness.
2. **Validate the training path.** Register the model in Flame, verify shifted targets, shared-pass gradients, memory bounds and checkpoint replay. Profile the fixed shapes with random weights.
3. **Measure opportunity.** Establish comparable full-depth controls. Run E0–E2 and the matched AttnRes pilot. Check whether a shallower exit wins at the same total cost and whether that gain exceeds the joint-training penalty.
4. **Measure recovery.** Train the controlled E3 arms for promising settings. Use E4 to select real exits on the held-out frontier. Keep routing and 1B instruction tuning separate.

## Sources and scope

- [Zaccone et al., *Prefix-LM*, arXiv v1](https://arxiv.org/pdf/2611.41819v1), §§3.1–3.3, Figs. 9–10 and Appendix C. The triangular maps, hierarchical normalization, cumulative classifier and width-only reference come from this work. The public version appeared after the draft’s cited [OpenReview submission](https://openreview.net/forum?id=iXcEcXVQ2F).
- *Depth adaptivity for Prefix-LM*, working draft dated 25 November 2026, supplied as `Prefix_LM_Depth_Adaptive (1).pdf`. Sections 5–6, pp. 27–35, define H1–H3, E0–E4, Table 12 and the follow-up questions.
- [Kimi Team, *Attention Residuals*](https://arxiv.org/pdf/2603.15031), §3 and Fig. 2, motivate learned depth queries, normalized keys and groups of sublayer outputs. Prefix-dependent scores, the shared exit query and six-sublayer grouping are design choices for this project.
- The integration targets [the fork at 24dea91](https://github.com/ACharacterInASimulation/flame/tree/24dea9133e2166da89a563afbdcefb7c55615646). See the [custom-model example](../../custom_models/sba/) and [training loop](../../flame/train.py).
