# Prefix-LM

The prefix runs along the hidden dimension. Each block adds 64 channels, one attention head and 256 FFN channels. Output block $r$ reads input blocks $1$ through $r$. LayerNorm computes its statistics over that same prefix. This lets narrower passes reuse the first channels and KV heads of wider passes.

The [E0 experiment](../../experiments/prefix_lm/README.md) trains each shape independently with additive pre-LN, RoPE and a tied classifier. [Model settings](../../configs/prefix_lm/gpt2_small.json) describe the largest shape.

- [Layers](layers.py) implement triangular projections and hierarchical normalization.
- [Attention](attention.py) and [RoPE](rotary.py) operate per head.
- [Model](modeling_prefix_lm.py) exposes the Hugging Face interface. The model API takes width in 64-channel blocks.
- [Progressive decoding](progressive.py) reuses cached prefixes when widening.
