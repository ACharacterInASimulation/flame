"""Compare A100 attention gradients on identical inputs from a saved training state."""
import argparse
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM
from custom_models.prefix_lm.attention import flash_attn_func, self_attention
from experiments.prefix_lm.tune_depth import train_chunks


def reference(q, k, v, upstream, *, include_value=False):
    """Explicit causal attention and its derivatives in double precision for one head."""
    q, k, v, upstream = (x.double() for x in (q, k, v, upstream))
    scale = q.size(-1) ** -0.5
    scores = q @ k.mT * scale
    mask = torch.ones_like(scores[0], dtype=torch.bool).tril()
    scores.masked_fill_(~mask, -torch.inf)
    prob = scores.softmax(-1)
    dp = upstream @ v.mT
    ds = prob * (dp - (prob * dp).sum(-1, keepdim=True))
    result = prob @ v, (ds @ k) * scale, (ds.mT @ q) * scale
    return (*result, prob.mT @ upstream) if include_value else result


def replay(q, k, v, upstream, dtype, backend, *, include_value=False):
    if backend == "flash_attn":
        packed = torch.stack((q, k, v), dim=2).unsqueeze(3).to(dtype).requires_grad_()
        out = self_attention(packed, None, backend).squeeze(2)
        (grad,) = torch.autograd.grad(out, packed, upstream.to(dtype))
        grads = grad.squeeze(3).unbind(2)
        return tuple(x.detach().double() for x in (out, *(grads if include_value else grads[:2])))
    inputs = [x[:, None].to(dtype).requires_grad_() for x in (q, k, v)]
    with sdpa_kernel(backend):
        out = F.scaled_dot_product_attention(*inputs, is_causal=True)
        grads = torch.autograd.grad(out, inputs if include_value else inputs[:2], upstream[:, None].to(dtype))
    return tuple(x.detach()[:, 0].double() for x in (out, *grads))


def errors(actual, expected):
    y, dq, dk = actual
    yr, dqr, dkr = expected
    norm = torch.linalg.vector_norm
    forward = norm(y - yr) / norm(yr).clamp_min(1e-30)
    backward = torch.hypot(norm(dq - dqr), norm(dk - dkr)) / torch.hypot(norm(dqr), norm(dkr)).clamp_min(1e-30)
    # Translating all keys in a sequence changes every score in a row equally.
    # Therefore the sum of the key gradients over positions must be zero.
    return forward, backward, norm(dk.sum(dim=1))


def capture(path, ids):
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg = PrefixLMConfig.from_dict(state["config"])
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = cfg.init_reference_depth is None
    # Always capture the same BF16 path, even when the weights came from the FP32 control.
    cfg.fp32_attention = False
    cfg.attention_backend = "sdpa"
    model = PrefixLMForCausalLM(cfg).train().cuda()
    model.load_state_dict(state["model"])
    qkvs, outputs = [], []

    def record_output(_, args):
        args[0].retain_grad()
        outputs.append(args[0])

    def record_qkv(packed, mask, backend):
        # Compare the operands actually entering attention, including post-RoPE Q/K.
        qkvs.append(packed.detach().transpose(2, 3).flatten(2))
        return self_attention(packed, mask, backend)

    for block in model.model.layers:
        block.attn.out.register_forward_pre_hook(record_output)
    with patch("custom_models.prefix_lm.layers.self_attention", record_qkv), torch.autocast("cuda", torch.bfloat16):
        loss = model(ids, labels=ids).loss
    loss.backward()
    name = path.parent.name if path.name == "resume.pt" else path.stem
    for layer, (packed, out) in enumerate(zip(qkvs, outputs, strict=True), 1):
        for head, (qkv, grad) in enumerate(zip(packed.split(3 * cfg.head_dim, -1),
                                               out.grad.split(cfg.head_dim, -1), strict=True), 1):
            if qkv.dtype != torch.bfloat16 or grad.dtype != torch.bfloat16:
                raise ValueError("Expected BF16 inputs and output gradients")
            yield name, state["step"], layer, head, loss.detach(), (*qkv.chunk(3, dim=-1), grad)


def measure(path, ids):
    for name, step, layer, head, loss, args in capture(path, ids):
        ref = reference(*args)
        flash = replay(*args, torch.bfloat16, SDPBackend.FLASH_ATTENTION)
        efficient = replay(*args, torch.float32, SDPBackend.EFFICIENT_ATTENTION)
        values = (loss, *(x.float().square().mean().sqrt() for x in args[:2]),
                  *errors(flash, ref), *errors(efficient, ref))
        print(name, step, layer, head, *(f"{v.item():.7g}" for v in values), sep="\t", flush=True)


BACKENDS = (
    ("bf16_flash", torch.bfloat16, SDPBackend.FLASH_ATTENTION),
    ("bf16_math", torch.bfloat16, SDPBackend.MATH),
    ("fp32_efficient", torch.float32, SDPBackend.EFFICIENT_ATTENTION),
    ("fp32_math", torch.float32, SDPBackend.MATH),
)
if flash_attn_func is not None:
    BACKENDS += (("bf16_flash_attn", torch.bfloat16, "flash_attn"),)


def compare_backends(path, ids):
    """Hold BF16 Q/K/V and dO fixed. Include absolute error when true gradients vanish."""
    norm = torch.linalg.vector_norm
    for _, step, layer, head, loss, args in capture(path, ids):
        ref = reference(*args, include_value=True)
        true_norm = torch.hypot(norm(ref[1]), norm(ref[2]))
        for name, dtype, backend in BACKENDS:
            out = replay(*args, dtype, backend, include_value=True)
            y_rel, qk_rel, key_sum = errors(out[:3], ref[:3])
            qk_abs = torch.hypot(norm(out[1] - ref[1]), norm(out[2] - ref[2]))
            v_rel = norm(out[3] - ref[3]) / norm(ref[3]).clamp_min(1e-30)
            values = (loss, *(x.float().square().mean().sqrt() for x in args[:2]),
                      y_rel, true_norm, qk_abs, qk_rel, key_sum, v_rel)
            print("/".join(path.parts[-3:]), step, layer, head, name,
                  *(f"{v.item():.7g}" for v in values), sep="\t", flush=True)


def replay_update(path, directory, seed, compare=False, portable=False):
    """Compare the next real accumulated gradient at fixed weights, without an optimizer step."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    step = state["step"]
    batches = next(train_chunks(directory, seed, step + 1, start=step))[0].cuda()
    name = path.parent.name if path.name == "resume.pt" else path.stem
    if compare:
        name = "/".join(path.parts[-3:])
    modes = BACKENDS if compare else (("bf16", torch.bfloat16, None), ("fp32", torch.float32, None))
    for label, dtype, backend in modes:
        cfg = PrefixLMConfig.from_dict(state["config"])
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = cfg.init_reference_depth is None
        cfg.fp32_attention = dtype == torch.float32
        cfg.attention_backend = "flash_attn" if backend == "flash_attn" else "sdpa"
        if portable:
            cfg.fuse_triangular_linear = False
            cfg.fuse_hierarchical_norm = False
            cfg.fuse_prefix_loss = False
            label += "_portable"
        model = PrefixLMForCausalLM(cfg).train().cuda()
        model.load_state_dict(state["model"])
        total = torch.zeros((), device="cuda")
        with sdpa_kernel(backend) if cfg.attention_backend == "sdpa" and backend is not None else nullcontext():
            for ids in batches:
                with torch.autocast("cuda", torch.bfloat16):
                    loss = model(ids, labels=ids.long()).loss / len(batches)
                loss.backward()
                total += loss.detach()
        norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
        bias = torch.stack([layer.attn.qkv.bias.grad.view(-1, 3, cfg.head_dim)[:, 1].norm()
                            for layer in model.model.layers])
        print(name, step + 1, seed, label, f"{total.item():.7g}",
              f"{norm.item():.7g}", bias.argmax().item() + 1, f"{bias.max().item():.7g}", sep="\t", flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing train.bin, val.bin and the corpus manifest")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--next-update-seed", type=int, help="Replay the next training update for this data seed")
    parser.add_argument("--compare-backends", action="store_true",
                        help="Include math SDPA, value gradients and external flash-attn when installed")
    parser.add_argument("--portable", action="store_true",
                        help="Use PyTorch projections, normalization and cross-entropy for a next-update replay")
    parser.add_argument("--validation-offset", type=int, default=0,
                        help="Index of the first of four 1,024-token validation windows")
    args = parser.parse_args()
    if args.portable and args.next_update_seed is None:
        parser.error("--portable requires --next-update-seed")
    if args.validation_offset < 0 or (args.validation_offset and args.next_update_seed is not None):
        parser.error("--validation-offset requires a nonnegative offset and validation mode")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if args.next_update_seed is None:
        tokens = np.fromfile(args.data / "val.bin", dtype="<u2", count=4096, offset=2048 * args.validation_offset)
        if tokens.size != 4096:
            parser.error("Need four complete validation windows")
        ids = torch.from_numpy(tokens.astype("int64"))
        if args.compare_backends:
            print("model\tstep\tlayer\thead\tbackend\tce\tq_rms\tk_rms\ty_rel\tqk_norm\tqk_abs\tqk_rel\tkey_sum\tv_rel")
        else:
            print("model\tstep\tlayer\thead\tce\tq_rms\tk_rms\tbf16_y_err\tbf16_qk_err\tbf16_key_sum"
                  "\tfp32_y_err\tfp32_qk_err\tfp32_key_sum")
        for path in args.checkpoints:
            (compare_backends if args.compare_backends else measure)(path, ids.view(4, 1024).cuda())
    else:
        print("model\tstep\tseed\tattention\ttrain_ce\tgrad_norm\tpeak_bias_layer\tpeak_key_bias_grad")
        for path in args.checkpoints:
            replay_update(path, args.data, args.next_update_seed, args.compare_backends, args.portable)
