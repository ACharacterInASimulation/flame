"""Independent FP64 references used by the Prefix-LM gradient tests."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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
                                       model.config.num_hidden_layers, e0=model.config.mu_elastic_hidden)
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
