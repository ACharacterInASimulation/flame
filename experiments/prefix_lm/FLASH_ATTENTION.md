# FlashAttention for Prefix-LM

**22 December 2026.** The main speedups are from document-aware attention on segmented batches and CUDA Graph replay during gradient accumulation on small models. At full width on ordinary fixed-length inputs, PyTorch already has a fast fused attention path. The external package also reproduces the attention-gradient problem on the failed 64-channel checkpoint.

## What changed

The [FLA layer used here](https://github.com/fla-org/flash-linear-attention/blob/42c22207f6767e7cf5e46e89be70fd0d9040776d/fla/layers/attn.py) calls the external [FlashAttention package](https://github.com/Dao-AILab/flash-attention#how-to-use-flashattention). Its full module also creates dense projections and applies rotary positions. Prefix-LM needs triangular projections and learned absolute positions. We reuse the external attention kernels and FLA fused cross-entropy, retaining the prefix-specific layers.

- [Attention dispatch](../../custom_models/prefix_lm/attention.py) handles fixed lengths with packed QKV, packed documents with variable-length QKV and KV-cache decoding with separate Q, K and V. All modes respect the deterministic setting. Explicit padding masks retain SDPA. The `auto` policy falls back to SDPA on CPU, FP32, incompatible devices or missing packages.
- [Block implementation](../../custom_models/prefix_lm/layers.py) keeps the per-head QKV order and checkpoint names. A strided view feeds the external kernel. With one active head the cuBLAS projection is already dense, so the conversion kernels are unnecessary.
- [Individual training](tune_depth.py) accepts `--attention-backend flash_attn` to require the external package for BF16 runs. The new `--cuda-graph` option replays one forward and backward at a time. The first three microbatches warm up on real data. Clipping, optimizer, scheduler, data loading and checkpointing remain outside capture. The graph requires persistent gradient buffers and a fixed accumulation count. Old resumable trials with no backend field retain SDPA.

## Three-layer individual training

[Update measurements](numerics/flash_accumulation.tsv) show input tokens/s on an A100 40 GB. Each optimizer step accumulates 64 microbatches of four 1,024-token sequences. The timed region includes clipping and AdamW with deterministic algorithms enabled. Inputs are preloaded. The table reports medians of updates 4–11, excluding compilation, data loading, checkpoints and validation. One timing run per width and setting, seed 314, Gaussian first-row std 0.01 with row scaling, 500-step warmup towards 0.0024. These are timing controls, with no LR or initialization selection.

| Width | SDPA | External FlashAttention | External + graph | Combined vs SDPA |
|---:|---:|---:|---:|---:|
| 64 | 350,477 | 387,085 | 756,661 | 2.16× |
| 768 | 214,243 | 211,443 | 217,707 | 1.02× |

Separate runs using the actual trainer yielded bit-identical model weights and AdamW moments between external attention with and without replay after 17 updates at width 64 and 10 at width 768. A two-step pause and resume also produced a screening score on 4,190,208 targets. The small-model speedup includes reduced host launch overhead and can vary with CPU load.

## Widest exit, 768 channels and 12 layers

[Full measurements](numerics/flash_training.tsv) use four 1,024-token rows from the packed FineWeb-Edu corpus. The segmented case concatenates them into one 4,096-token stream with explicit boundaries and reset positions. Both layouts predict 4,092 targets. The individual grid uses fixed-length rows. Storing data in a packed binary file alone does not activate the variable-length kernel.

Each cell below is the median of three runs in input tokens/s. Each run measures 50 compiled BF16 updates after 10 warmups, with seed 42 and one optimizer step per batch. Backend order reverses on the second run. Here the optional graph captures the entire benchmark update, including AdamW. The individual trainer above captures only forward and backward. The uncaptured timings vary with host load, especially for full attention residuals.

| Input | Replay | Residual | SDPA | External | Ratio |
|---|---|---|---:|---:|---:|
| Fixed | Off | Pre-LN | 145,655 | 141,035 | 0.97× |
| Fixed | Off | Full AttnRes | 97,265 | 99,777 | 1.03× |
| Fixed | On | Pre-LN | 155,818 | 155,911 | 1.00× |
| Fixed | On | Full AttnRes | 113,420 | 113,574 | 1.00× |
| Segmented | Off | Pre-LN | 59,099 | 131,872 | 2.23× |
| Segmented | Off | Full AttnRes | 52,102 | 81,600 | 1.57× |
| Segmented | On | Pre-LN | 61,732 | 153,595 | 2.49× |
| Segmented | On | Full AttnRes | 53,663 | 112,490 | 2.10× |

## Follow-up kernel audit

The afternoon check on 22 December used the individual trainer's compiled microbatch backward and deterministic CUDA Graph replay on an A100 40 GB. Each row sums average CUDA kernel times over five replays at fixed weights. The inputs are four 1,024-token FineWeb-Edu rows. Values are milliseconds for forward and backward together. They exclude the optimizer, clipping and validation. The selected columns omit GEMMs, reductions, copies and other operations, so they do not sum to the total.

| Channels × layers | Residual | Total GPU kernels | FLA CE alone | FlashAttention | Prefix norm | Weight conversion | Prefix AttnRes mixing |
|---|---|---:|---:|---:|---:|---:|---:|
| 64 × 3 | Pre-LN | 3.66 | 0.99 | 0.56 | 0.11 | 0 | — |
| 384 × 3 | Pre-LN | 6.52 | 0.99 | 0.60 | 0.21 | 0.08 | — |
| 768 × 12 | Pre-LN | 26.83 | 0.98 | 3.87 | 1.25 | 0.62 | — |
| 768 × 12 | Full AttnRes | 38.84 | 0.98 | 3.87 | 1.33 | 0.59 | 9.87 |

The [FLA transformer](https://github.com/fla-org/flash-linear-attention/blob/42c22207f6767e7cf5e46e89be70fd0d9040776d/fla/models/transformer/modeling_transformer.py) also separates configuration, layers, backbone and language head. Its RMSNorm, rotary embeddings and gated MLP differ from this model. FLA's [depth mixer](https://github.com/fla-org/flash-linear-attention/blob/42c22207f6767e7cf5e46e89be70fd0d9040776d/fla/ops/attnres/naive.py) scores each source across the full feature vector. Direct substitution would let later channels affect earlier blocks. FLA's group linear layer uses independent groups, whereas a triangular row reads all preceding groups.

Two opportunities remain for measurement. The [individual validation loop](tune_depth.py) materializes FP32 logits for unreduced cross-entropy. FLA's unreduced CE could remove this cast if per-window scores agree. The full AttnRes backward alone used 6.43 ms and warrants profiling the query-gradient reduction and history reads. The audit did not benchmark replacement kernels or change the model.

## Numerical limits

The [same-input head replay](numerics/external_flash_heads.tsv) compares both fused implementations with explicit FP64 attention. At the successful width-64, three-layer checkpoint trained at LR 0.0024, external FlashAttention had relative Q/K gradient errors between 0.0038 and 0.0367 across three layers on the sampled windows. At the already collapsed LR 0.0037 checkpoint at step 7,680, layer two had Q/K RMS above 4,000. The reference Q/K gradient norm was 0.01237. Absolute error reached 328.34 with external attention and 8.07 with PyTorch Flash.

| Backend | Pre-clip norm on the [same next update](numerics/external_flash_update.tsv) |
|---|---:|
| BF16 PyTorch Flash | 1,882,499 |
| BF16 external FlashAttention | 17,551,540 |
| BF16 PyTorch math | 0.788 |
| FP32 PyTorch math | 0.767 |

These are replays of one failed state. They establish sensitivity to the backward implementation. They do not identify the trigger of the earlier collapse. Keep the attention backend fixed within an LR comparison. Check suspicious checkpoints against the math backend before interpreting results. See the [earlier audit](NUMERICAL_AUDIT.md).

## Reproduction

On this cluster the project-local `.venv/bin/python` loads existing PyTorch, FLA and TorchTitan dependencies through `flame_deps.pth`. Its local FlashAttention 2.8.3.post2 build targets SM80 and PyTorch 2.15.0+cu132. The upstream source distribution used CUDA 13.2, C++20 for the PyTorch headers and upstream flags disabling unused dropout, local windows, ALiBi and softcap. Use a matching build on other machines. The model depends only on the public FlashAttention 2 APIs. No compiler artifacts are required in Git.

Run from the repository root on an allocated A100 with `DATA` set to the packed corpus path. Repeat the widest benchmark for both backends, adding `--segmented` and/or `--cuda-graph` for the other rows.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -m experiments.prefix_lm.benchmark_widest --packed-bin "$DATA" \
  --warmup 10 --steps 50 --attention-backend flash_attn
.venv/bin/python -m experiments.prefix_lm.benchmark_accumulation --data "$DATA" --width 1
.venv/bin/python -m experiments.prefix_lm.benchmark_accumulation --data "$DATA" --width 12
.venv/bin/python -m experiments.prefix_lm.check_attention_precision "$DATA" "$CHECKPOINT" --compare-backends
.venv/bin/python -m experiments.prefix_lm.check_attention_precision "$DATA" "$CHECKPOINT" --compare-backends --next-update-seed 42
.venv/bin/python -m pytest -q tests/test_prefix_lm*.py
```
