"""Independent checks of the pre-LN computation, numerical limits and optimizer update."""
import pytest
import torch
import torch.nn.functional as F

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM
from custom_models.prefix_lm.layers import HierarchicalLayerNorm
from prefix_lm_reference import compare, evaluate, reference

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("width,depth", [(1, 3), (3, 6)])
def test_independent_preln_gradients(device, width, depth):
    torch.manual_seed(42)
    cfg = PrefixLMConfig(hidden_size=64 * width, num_attention_heads=width, num_hidden_layers=depth,
                         exit_widths=[width], loss_type="cross_entropy", membership_normalized_gradients=False,
                         triangular_backend="cublas", completep_base_depth=3 if depth > 3 else None)
    cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 129, 1, 2
    model = PrefixLMForCausalLM(cfg).to(device).train()
    ids = torch.randint(cfg.vocab_size, (2, 13), device=device)
    labels = ids.clone()
    labels[0, 3] = -100
    expected = evaluate(model, ids, labels, "reference")
    for mode in (["fp32", "bf16"] if device == "cuda" and torch.cuda.is_bf16_supported() else ["fp32"]):
        result = evaluate(model, ids, labels, mode)
        metrics, worst = compare(result, expected)
        _, loss_err, states, inputs, params, worst_rel, _ = metrics
        assert loss_err < (0.004 if mode == "bf16" else 3e-6)
        assert max(states, inputs, params, worst_rel) < (0.025 if mode == "bf16" else 5e-6), worst


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("width", [1, 3, 12])
def test_shifted_prefix_moments(device, width):
    torch.manual_seed(123)
    norm = HierarchicalLayerNorm(PrefixLMConfig()).to(device)
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    offset = torch.tensor([-1000., -10., 0., 100., 1000.], device=device).view(1, -1, 1)
    x = (0.05 * torch.randn(2, 5, width * 64, device=device) + offset).requires_grad_()
    y = norm(x)
    z = torch.cat([F.layer_norm(x[..., :i].double(), (i,), eps=norm.eps)[..., -64:]
                   for i in range(64, x.size(-1) + 1, 64)], -1)
    expected = z * norm.weight[:x.size(-1)] + norm.bias[:x.size(-1)]
    dy = torch.randn_like(y)
    inputs = x, norm.weight, norm.bias
    torch.testing.assert_close(y.double(), expected, atol=3e-5, rtol=1e-5)
    for actual, ref in zip(torch.autograd.grad(y, inputs, dy),
                           torch.autograd.grad(expected, inputs, dy.double()), strict=True):
        torch.testing.assert_close(actual, ref, atol=3e-4, rtol=3e-5)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_checkpoint_fp32_attention(device, dtype):
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    torch.manual_seed(42)
    cfg = PrefixLMConfig(vocab_size=31, bos_token_id=1, eos_token_id=2, hidden_size=128,
                         num_hidden_layers=2, num_attention_heads=2, fp32_attention=True)
    model = PrefixLMForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    ids = torch.randint(31, (2, 6), device=device)
    with torch.no_grad():
        for width in (1, 2):
            output = model(ids, width=width, use_cache=True)
            cache = getattr(output, "cache", getattr(output, "past_key_values", None))
            assert cache[0][0].dtype == cache[0][1].dtype == torch.float32
            decoder = model.progressive_decoder()
            decoder.append(ids[:, :3])
            actual = decoder.append(ids[:, 3:], width=width)
            assert decoder.buffers[width - 1][0, "key"].dtype == torch.float32
            torch.testing.assert_close(actual, output.logits[:, -1].float(), rtol=0.03, atol=0.004)


def test_explicit_attention_backward_including_values():
    torch.manual_seed(1)
    q, k, v, dy = torch.randn(4, 2, 13, 64, dtype=torch.float64).unbind()
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    output = F.scaled_dot_product_attention(*inputs, is_causal=True)
    expected = (output, *torch.autograd.grad(output, inputs, dy))
    torch.testing.assert_close(reference(*inputs, dy, include_value=True), expected)


@cuda
def test_accumulated_clipped_adamw():
    """Compare fused AdamW against the closed-form first update for both epsilon groups."""
    torch.manual_seed(42)
    cfg = PrefixLMConfig(hidden_size=64, num_attention_heads=1, num_hidden_layers=6,
                         loss_type="cross_entropy", membership_normalized_gradients=False,
                         triangular_backend="cublas", completep_base_depth=3)
    cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 129, 1, 2
    model = PrefixLMForCausalLM(cfg).cuda().train()
    lr = 0.0037
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-8, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    model.configure_depth_optimizer(opt)
    batches = torch.randint(129, (2, 2, 17), device="cuda")
    for ids in batches:
        (model(ids, labels=ids).loss / len(batches)).backward()
    params = dict(model.named_parameters())
    full = model(batches.flatten(0, 1), labels=batches.flatten(0, 1)).loss
    ref = torch.autograd.grad(full, tuple(params.values()))
    for param, g in zip(params.values(), ref, strict=True):
        torch.testing.assert_close(param.grad, g, rtol=1e-4, atol=2e-6)
    norm = torch.cat([p.grad.flatten().double() for p in params.values()]).norm()
    assert norm > 1
    expected = {}
    for name, p in params.items():
        eps = 5e-9 if name.startswith("model.layers.") else 1e-8
        g = p.grad.double() / (norm + 1e-6)
        expected[name] = p.detach().double() * (1 - lr * 0.1) - lr * g / (g.abs() + eps)
    actual_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    torch.testing.assert_close(actual_norm.double(), norm, rtol=1e-6, atol=1e-6)
    opt.step()
    for name, p in params.items():
        torch.testing.assert_close(p.double(), expected[name], rtol=1e-6, atol=2e-7)


@cuda
@pytest.mark.parametrize("objective,backend", [
    ("hsd", "bmm"), ("cross_entropy", "bmm"), ("cross_entropy", "auto"), ("cross_entropy", "parallel"),
])
def test_joint_cuda_loss_against_explicit_fp64(objective, backend):
    """Independent per-exit gradients, including detached teachers and a tail tile."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    from custom_models.prefix_lm.readout import prefix_loss

    torch.manual_seed(42)
    vocab, width = 4099, 4
    x = torch.randn(2, 10, 64 * width, device="cuda", requires_grad=True)
    w = (0.02 * torch.randn(vocab, 64 * width, device="cuda")).requires_grad_()
    targets = torch.randint(vocab, (2, 9), device="cuda")
    targets[0, 2] = -100
    targets[1, 1] = vocab - 1
    widths = list(range(1, width + 1))
    with torch.autocast("cuda", torch.bfloat16):
        loss = prefix_loss([x], w, targets, widths, [3], objective, 13, True, backend)
    xr, wr = (p.detach().bfloat16().double().requires_grad_() for p in (x, w))
    valid = targets != -100
    h = xr[:, :-1][valid]
    logits = [h[:, :64 * r] @ wr[:, :64 * r].T for r in widths]
    terms = [F.cross_entropy(logits[-1], targets[valid])]
    for i, z in enumerate(logits[:-1]):
        if objective == "hsd":
            teacher = logits[i + 1].detach().softmax(-1)
            terms.append(F.kl_div(z.log_softmax(-1), teacher, reduction="batchmean"))
        else:
            terms.append(F.cross_entropy(z, targets[valid]))
    expected = sum(terms) / width
    torch.testing.assert_close(loss.double(), expected, atol=0.001, rtol=1e-5)
    for g, ref in zip(torch.autograd.grad(loss, (x, w)), torch.autograd.grad(expected, (xr, wr)), strict=True):
        assert (g.double() - ref).norm() / ref.norm() < 0.007


@cuda
def test_attnres_cuda_against_per_prefix_fp64():
    from custom_models.prefix_lm.attnres import PrefixAttnRes

    torch.manual_seed(42)
    layer = PrefixAttnRes(PrefixLMConfig()).cuda()
    with torch.no_grad():
        layer.query.normal_(std=0.02)
    sources = tuple(torch.randn(2, 5, 768, device="cuda", requires_grad=True) for _ in range(25))
    assert layer._can_fuse(sources)
    actual = layer(sources)
    src = torch.stack(sources).double()
    pieces = []
    for r in range(1, 13):
        q = layer.query[:r].flatten().double()
        values = src[..., :64 * r]
        keys = F.rms_norm(values, (64 * r,), eps=layer.eps)
        weights = (keys @ q).softmax(0)
        pieces.append((weights[..., None] * values[..., -64:]).sum(0))
    expected = torch.cat(pieces, -1)
    torch.testing.assert_close(actual.double(), expected, rtol=2e-5, atol=2e-6)
    dy = torch.randn_like(actual)
    params = layer.query, *sources
    for g, ref in zip(torch.autograd.grad(actual, params, dy),
                      torch.autograd.grad(expected, params, dy.double()), strict=True):
        assert (g - ref).norm() / ref.norm() < 1e-5


@pytest.mark.parametrize("device", devices)
def test_segmented_backward_matches_separate_examples(device):
    torch.manual_seed(42)
    cfg = PrefixLMConfig(vocab_size=129, bos_token_id=1, eos_token_id=2, hidden_size=128,
                         num_hidden_layers=3, num_attention_heads=2, exit_widths=[2])
    model = PrefixLMForCausalLM(cfg).to(device).train()
    ids = torch.randint(129, (1, 18), device=device)
    ends = torch.tensor([0, 7, 18], dtype=torch.int32, device=device)
    actual = model(ids, labels=ids, cu_seqlens=ends).loss
    expected = sum((part.size(1) - 1) * model(part, labels=part).loss for part in ids.split([7, 11], 1)) / 16
    torch.testing.assert_close(actual, expected)
    params = tuple(model.parameters())
    for a, b in zip(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params), strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
