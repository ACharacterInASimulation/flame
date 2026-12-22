"""Audit the individual pre-LN models against a small, unfused FP64 implementation.

Run from the repo root with python -m experiments.prefix_lm.audit_preln.
No optimizer steps are taken. --data uses a real 4 x 1024 batch and the GPT-2 vocabulary.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from custom_models.prefix_lm import PrefixLMForCausalLM
from experiments.prefix_lm.tune_depth import trial_config


def reference_model(params, ids, labels, width, depth, *, e0=False):
    """Evaluate rows, prefix statistics, causal attention and tied CE without model code."""
    wte = params["model.embeddings.weight"]
    x = wte[ids]
    if e0:
        # Independent complex-valued definition of split-half RoPE.
        positions = torch.arange(ids.size(1), device=ids.device, dtype=wte.dtype)
        frequencies = 10000.0 ** (-torch.arange(32, device=ids.device, dtype=wte.dtype) / 32)
        phase = positions[:, None] * frequencies
        rotation = torch.polar(torch.ones_like(phase), phase)

        def rotate(t):
            z = torch.complex(*t.chunk(2, dim=-1)) * rotation
            return torch.cat((z.real, z.imag), dim=-1)
    else:
        x = x + params["model.position_embeddings.weight"][:ids.size(1)]
    residual = 1 if e0 else 3 / depth
    states = [x]
    mask = torch.ones((ids.size(1), ids.size(1)), device=ids.device, dtype=torch.bool).triu(1)

    def project(z, name, out_block):
        rows = []
        for r in range(1, width + 1):
            start = r * (r - 1) // 2
            weight = params[name + ".weight"][start:start + r].reshape(out_block, -1)
            if e0 and name.endswith("mlp.down"):
                weight = weight / 4
            rows.append(z[..., :weight.size(1)] @ weight.T + params[name + ".bias"][r - 1])
        return torch.cat(rows, -1)

    def norm(z, name):
        parts = [F.layer_norm(z[..., :h], (h,), eps=1e-5)[..., -64:] for h in range(64, width * 64 + 1, 64)]
        return torch.cat(parts, -1) * params[name + ".weight"] + params[name + ".bias"]

    for layer in range(depth):
        prefix = f"model.layers.{layer}."
        packed = project(norm(x, prefix + "attn_norm"), prefix + "attn.qkv", 192)
        heads = []
        for head in packed.split(192, -1):
            q, k, v = head.split(64, -1)
            if e0:
                q, k = rotate(q), rotate(k)
            scores = (q @ k.mT) / 8
            heads.append(scores.masked_fill(mask, -torch.inf).softmax(-1) @ v)
        x = x + residual * project(torch.cat(heads, -1), prefix + "attn.out", 64)
        up = project(norm(x, prefix + "mlp_norm"), prefix + "mlp.up", 256)
        gelu = 0.5 * up * (1 + torch.tanh((2 / torch.pi)**0.5 * (up + 0.044715 * up**3)))
        x = x + residual * project(gelu, prefix + "mlp.down", 64)
        states.append(x)
    states[-1] = norm(x, "model.norm")
    h = states[-1][:, :-1].reshape(-1, width * 64)
    targets = labels[:, 1:].flatten()

    def ce(z, y):
        return F.cross_entropy(z @ wte.T, y, reduction="sum")

    # Recompute vocab logits in backward to bound the FP64 working set.
    if targets.numel() > 256:
        loss = sum(checkpoint(ce, z, y, use_reentrant=False)
                   for z, y in zip(h.split(256), targets.split(256), strict=True))
    else:
        loss = ce(h, targets)
    return loss / (targets != -100).sum().clamp_min(1), states


def evaluate(model, ids, labels, mode):
    params = dict(model.named_parameters())
    if model.lm_head.weight is not model.model.embeddings.weight:
        raise AssertionError("The GPT-2 classifier must share the token embedding")
    if mode == "reference":
        params = {name: p.detach().double().requires_grad_() for name, p in params.items()}
        loss, states = reference_model(params, ids, labels, model.config.num_attention_heads,
                                       model.config.num_hidden_layers, e0=model.config.init_reference_depth is not None)
    else:
        with torch.autocast(ids.device.type, torch.bfloat16, enabled=mode == "bf16"):
            output = model(ids, labels=labels, output_hidden_states=True)
        loss, states = output.loss, output.hidden_states
    grads = torch.autograd.grad(loss, [states[0], *params.values()])
    return loss.detach(), [s.detach() for s in states], dict(zip(["input", *params], grads, strict=True))


def distances(actual, expected):
    """Return per-tensor relative L2, absolute L2 errors and reference norms."""
    if len(expected) != len(actual):
        raise AssertionError("Different number of outputs")
    norm = torch.linalg.vector_norm
    absolute = torch.stack([norm(a.double() - b) for a, b in zip(actual, expected, strict=True)])
    scale = torch.stack([norm(b) for b in expected])
    return absolute / scale.clamp_min(1e-30), absolute, scale


def compare(actual, expected):
    loss, states, grads = actual
    ref_loss, ref_states, ref_grads = expected
    assert list(grads) == list(ref_grads)
    dh = distances(states, ref_states)[0]
    rel, err, norm = distances(list(grads.values()), list(ref_grads.values()))
    global_grad = err[1:].norm() / norm[1:].norm().clamp_min(1e-30)
    metrics = torch.stack([ref_loss, (loss - ref_loss).abs(), dh.max(), rel[0], global_grad, rel[1:].max(),
                           err[1:].max()])
    if not torch.isfinite(metrics).all():
        raise AssertionError("Non-finite metric")
    return metrics.tolist(), list(grads)[1 + rel[1:].argmax().item()]


def audit(width, depth, data, compile_blocks, fp32_attention, e0=False):
    torch.manual_seed(42)
    cfg = trial_config(width, depth, "completep" if depth > 3 and not e0 else "add",
                       fp32_attention=fp32_attention, row_init_std=0.02 if e0 else None, e0=e0)
    if data is None:
        cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 257, 1, 2
    model = PrefixLMForCausalLM(cfg).cuda().train()
    if data is None:
        ids = torch.randint(257, (2, 17), device="cuda")
    else:
        tokens = np.fromfile(data / "val.bin", dtype="<u2", count=4096)
        ids = torch.from_numpy(tokens.astype("int64")).reshape(4, 1024).cuda()
    labels = ids.clone()
    if data is None:
        labels[0, 4] = -100
    expected = evaluate(model, ids, labels, "reference")
    if compile_blocks:
        model.compile_blocks()
    for mode in ("fp32", "bf16"):
        if mode == "fp32" and (fp32_attention or compile_blocks):
            continue
        actual = evaluate(model, ids, labels, mode)
        metrics, worst = compare(actual, expected)
        print(width, depth, mode, int(compile_blocks), int(fp32_attention), ids.numel(), cfg.vocab_size,
              len(actual[2]) - 1, *(f"{v:.8g}" for v in metrics), worst, sep="\t", flush=True)
        del actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=range(1, 13))
    parser.add_argument("--depths", type=int, nargs="+", default=(3, 6, 9, 12))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--compile-blocks", action="store_true")
    parser.add_argument("--fp32-attention", action="store_true")
    parser.add_argument("--e0", action="store_true", help="Check the RoPE and six-layer reference recipe")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if args.e0:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    print("width\tdepth\tdtype\tcompiled\tfp32_attention\ttokens\tvocab\tparams\tref_loss\tabs_loss_err"
          "\tstate_rel_max\tinput_grad_rel\tparam_grad_rel\tparam_grad_rel_max\tparam_grad_abs_max\tworst_param")
    for k in args.widths:
        if args.compile_blocks:
            # Width changes the static block shape. Isolate compiler caches as
            # the single-model trainer does, even when auditing all 12 widths.
            torch.compiler.reset()
        for d in args.depths:
            audit(k, d, args.data, args.compile_blocks, args.fp32_attention, args.e0)
