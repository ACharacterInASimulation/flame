# E0 · Independent Prefix-LMs

Train one additive pre-LN model per shape, with 12 widths (64–768 in steps of 64) and four depths (3, 6, 9, 12). Each model uses RoPE, tied GPT-2 embeddings and one next-token loss. See [results](E0_RESULTS.md), [settings](../../configs/prefix_lm/study.json) and [FLOPs](../../benchmarks/prefix_lm/FLOPS.md).

## Run

Run from the repository root in the [Flame environment](../../README.md). Use `--data PATH` for an existing [FineWeb-Edu corpus](../../configs/prefix_lm/fineweb_edu_50b_gpt2/dataset_manifest.json) or build it once with `python -m experiments.prefix_lm.prepare_data`. If you have only the packed binaries, verify and link them without modifying the originals.

```bash
python -m experiments.prefix_lm.prepare_data --link-existing /path/to/binaries --output exp/e0-data
python -m experiments.prefix_lm.train --check-data --data exp/e0-data
```

The first command checks both files against the pinned SHA-256 hashes. The second replays the validation windows and the first 9,537 training updates on CPU. Use the same data directory for every model.

```bash
python -m experiments.prefix_lm.train --width 384 --depth 6 --data exp/e0-data --run
```

Width is in channels. Omit `--run` to preview. Repeat the command to resume. Each run uses one GPU with BF16 autocast, FlashAttention and CUDA graphs. Use `--pause-at UNIX_SECONDS` to save and stop between updates. Run `python -m experiments.prefix_lm.grid` to print the verified results table. Both commands accept `--root PATH` for a custom output directory.

## Training

Seed 45 fixes initialization and data order. Each of 76,294 updates uses 256 windows of 1,024 tokens. AdamW uses β = (0.9, 0.95), ε = 1e−8, global gradient clipping at 1, 500 warmup steps and a final 10% linear cooldown.

For hidden block row $r$ starting at 1, use LR $\eta_L/r$, decay $0.01r$ and weight standard deviation $0.04/\sqrt r$. The FFN down projection doubles this standard deviation and computes $Wx/4+b$. Tied embeddings use an initial standard deviation of 0.02. Embeddings, biases and norm parameters use the base LR and decay 0.01.

The default output root is `exp/prefix_lm/e0_rope/grid48`. Checkpoints at updates 8,583, 17,166 and 34,332 support 2.5B, 5B and 10B cooldowns. Use `--cooldown-from PATH` with `--steps 9537`, `19073` or `38147` respectively. Each budget has its own output directory.
