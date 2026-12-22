"""Localize normalization and projection error on frozen pre-LN training activations."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM
from custom_models.prefix_lm.layers import HierarchicalLayerNorm, TriangularLinear


def rel(x, y):
    return (x.double() - y).norm() / y.norm().clamp_min(1e-30)


def check(layer, x, dy):
    """Recompute one local Jacobian-vector product with a fixed upstream gradient."""
    params = (x, layer.weight, layer.bias)
    ref = [t.detach().double().requires_grad_() for t in params]
    z, weight, bias = ref
    if isinstance(layer, HierarchicalLayerNorm):
        # Inspect the FP32 operation before the following autocast store.
        parts = [F.layer_norm(z[..., :h], (h,), eps=layer.eps)[..., -64:] for h in range(64, z.size(-1) + 1, 64)]
        expected = torch.cat(parts, -1) * weight + bias
        actual = layer(x)
    else:
        # Match the operands seen by the tensor cores. Include weight unpack and gradient packing.
        features = z + (z.bfloat16().double() - z).detach()
        rows = []
        for r in range(1, layer.max_blocks + 1):
            start = r * (r - 1) // 2
            w = weight[start:start + r].reshape(layer.out_block, -1)
            # Round once before the FP64 graph to avoid an extra BF16 gradient cast.
            w = w + (w.bfloat16().double() - w).detach()
            b = bias[r - 1] + (bias[r - 1].bfloat16().double() - bias[r - 1]).detach()
            rows.append((features[..., :w.size(-1)] @ w.T) * layer.multiplier + b)
        expected = torch.cat(rows, -1)
        with torch.autocast("cuda", torch.bfloat16):
            actual = layer(x)
    grads = torch.autograd.grad(actual, params, dy)
    truth = torch.autograd.grad(expected, ref, dy.double())
    return (rel(actual, expected), *(rel(g, r) for g, r in zip(grads, truth, strict=True)))


def measure(path, ids):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = PrefixLMConfig.from_dict(state["config"])
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = cfg.init_reference_depth is None
    cfg.fp32_attention = False
    cfg.attention_backend = state["config"].get("attention_backend", "sdpa")
    model = PrefixLMForCausalLM(cfg).cuda().train()
    model.load_state_dict(state["model"])
    modules = {}
    handles = []

    def capture(module, args, output):
        output.retain_grad()
        modules[module] = (args[0].detach(), output)

    for layer in model.modules():
        if isinstance(layer, (HierarchicalLayerNorm, TriangularLinear)):
            handles.append(layer.register_forward_hook(capture))
    with torch.autocast("cuda", torch.bfloat16):
        loss = model(ids, labels=ids).loss
    loss.backward()
    for handle in handles:
        handle.remove()
    for name, layer in model.named_modules():
        if layer in modules:
            x, out = modules[layer]
            values = check(layer, x.requires_grad_(), out.grad)
            print("/".join(path.parts[-3:]), state["step"], name, *(f"{v.item():.7g}" for v in values),
                  sep="\t", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    ids = torch.from_numpy(np.fromfile(args.data / "val.bin", dtype="<u2", count=4096).astype("int64"))
    print("model\tstep\tmodule\tout_rel\tdx_rel\tdweight_rel\tdbias_rel")
    for path in args.checkpoints:
        measure(path, ids.view(4, 1024).cuda())
