"""Single-exit training, including the prefix-specific CUDA kernels."""
import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM, readout
from custom_models.prefix_lm.attnres import PrefixAttnRes
from custom_models.prefix_lm.layers import HierarchicalLayerNorm, TriangularLinear
from custom_models.prefix_lm.readout import single_exit_loss
from experiments.prefix_lm.benchmark_widest import CONFIGS, build_model

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
bf16 = pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires BF16 CUDA")


@pytest.fixture(autouse=True)
def rng():
    torch.manual_seed(123)


def test_widest_controls():
    with torch.device("meta"):
        sizes = {name: sum(p.numel() for p in build_model(name).parameters())
                 for name in ("gpt", "gpt2", "preln", "attnres")}
    assert sizes["attnres"] - sizes["preln"] == 24 * 768
    assert sizes["gpt2"] == 124439808
    for mode in ("preln", "attnres"):
        assert abs(sizes[mode] / sizes["gpt"] - 1) < 0.00025
        config = AutoConfig.from_pretrained(CONFIGS / f"gpt2_small_widest_{mode}.json")
        assert config.residual_mode == ("add" if mode == "preln" else "attnres")
        assert config.triangular_backend == "cublas"
    with pytest.raises(ValueError, match="triangular_backend"):
        PrefixLMConfig(triangular_backend="unknown")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=bf16)])
@pytest.mark.parametrize("ignore_all,tiled", [(False, False), (True, False), (False, True)])
def test_single_exit_cross_entropy(device, ignore_all, tiled, monkeypatch):
    if device == "cuda":
        pytest.importorskip("fla")
    x = torch.randn(2, 5, 128, device=device, requires_grad=True)
    w = torch.empty(129, 192, device=device).normal_(std=0.02).requires_grad_()
    labels = torch.tensor([[0, -100, 128, 6], [3, 8, 127, -100]], device=device)
    if ignore_all:
        labels.fill_(-100)
    if tiled:
        monkeypatch.setattr(readout, "_MAX_SINGLE_EXIT_ELEMENTS", 1)
    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        y = single_exit_loss(x, w, labels, chunk_tokens=3)
        z = F.linear(x[:, :-1], w[:, :128])
        ref = F.cross_entropy(z.float().flatten(0, 1), labels.flatten(), reduction="sum") / labels.ne(-100).sum().clamp_min(1)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    dx, dw = torch.autograd.grad(y, (x, w))
    for got, expected in zip((dx, dw), torch.autograd.grad(ref, (x, w))):
        torch.testing.assert_close(got, expected, rtol=0.01, atol=3e-5)
    assert dx[:, -1].count_nonzero() == 0
    assert dw[:, 128:].count_nonzero() == 0


@cuda
@pytest.mark.parametrize("width", [3, 12])
def test_fused_norm_gradients(width):
    pytest.importorskip("triton")
    norm = HierarchicalLayerNorm(PrefixLMConfig()).cuda()
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    ref = copy.deepcopy(norm)
    ref.fuse = False
    x = torch.randn(2, 7, width * 64, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    y, expected = norm(x), ref(x)
    torch.testing.assert_close(y, expected, atol=2e-6, rtol=1e-5)
    grads = torch.autograd.grad(y, (x, *norm.parameters()), dy)
    refs = torch.autograd.grad(expected, (x, *ref.parameters()), dy)
    for actual, reference in zip(grads, refs):
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=2e-5)


@bf16
@pytest.mark.parametrize("width,n,dtype", [(1, 2, torch.float32), (3, 4, torch.float32), (12, 24, torch.bfloat16)])
def test_fused_prefix_mix_and_history_gradients(width, n, dtype):
    pytest.importorskip("triton")
    config = PrefixLMConfig()
    a, b = PrefixAttnRes(config).cuda(), PrefixAttnRes(config).cuda()
    with torch.no_grad():
        a.query.normal_(std=0.04)
        b.query.normal_(std=0.04)
    sources = tuple(torch.randn(7, 64 * width, device="cuda", dtype=dtype if i else torch.float32, requires_grad=True)
                    for i in range(n + 1))
    inputs = (a.query, b.query, *sources)
    dy = torch.randn_like(sources[0])

    def run():
        first, history = a(sources[:-1], carry=True)
        last = b((*history, sources[-1]))
        out = first + last
        return out, torch.autograd.grad(out, inputs, dy)

    with patch("torch.stack", side_effect=AssertionError("fused path must read raw sources")):
        output, gradients = run()
    a.fuse = b.fuse = False
    expected, references = run()
    torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)
    for got, ref in zip(gradients, references):
        if ref.dtype == torch.bfloat16:
            assert (got.float() - ref.float()).norm() < 0.01 * ref.float().norm()
        else:
            torch.testing.assert_close(got, ref, rtol=3e-5, atol=2e-5)


@bf16
@pytest.mark.parametrize("bias", [False, True])
def test_cublas_projection(bias):
    pytest.importorskip("triton")
    proj = TriangularLinear(3, 64, 192, bias, backend="cublas").cuda()
    ref = copy.deepcopy(proj)
    ref.fuse = False
    x = torch.randn(2, 7, 192, device="cuda", requires_grad=True)
    with torch.autocast("cuda", torch.bfloat16):
        y, expected = proj(x), ref(x)
    dy = torch.randn_like(y)
    torch.testing.assert_close(y, expected)
    grads = torch.autograd.grad(y, (x, *proj.parameters()), dy)
    refs = torch.autograd.grad(expected, (x, *ref.parameters()), dy)
    for actual, reference in zip(grads, refs):
        torch.testing.assert_close(actual, reference)
    # The first block must be independent of all later inputs even in training.
    assert torch.autograd.grad(proj(x.bfloat16())[..., :192].sum(), x)[0][..., 64:].count_nonzero() == 0


@cuda
@pytest.mark.parametrize("group", [1, 3])
def test_fused_history_with_intermediate_readout(group):
    """An early exit and a later reader can both backpropagate into the same source."""
    pytest.importorskip("triton")
    config = PrefixLMConfig(hidden_size=192, num_attention_heads=3, num_hidden_layers=3, vocab_size=129,
                            exit_depths=[1, 3], residual_mode="attnres", attnres_group_sublayers=group,
                            loss_type="cross_entropy", fuse_prefix_loss=False)
    model = PrefixLMForCausalLM(config).cuda()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrefixAttnRes):
                module.query.normal_(std=0.04)
    ref = copy.deepcopy(model)
    for module in ref.modules():
        if isinstance(module, (PrefixAttnRes, HierarchicalLayerNorm)):
            module.fuse = False
    ids = torch.randint(129, (2, 7), device="cuda")
    actual = model(ids, labels=ids).loss
    expected = ref(ids, labels=ids).loss
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for p, q in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5)


@bf16
@pytest.mark.parametrize("mode", ["add", "attnres"])
def test_widest_update_preserves_narrow_states(mode):
    pytest.importorskip("triton")
    cfg = PrefixLMConfig(hidden_size=192, num_attention_heads=3, num_hidden_layers=2, vocab_size=257,
                         exit_widths=[3], residual_mode=mode, loss_type="cross_entropy",
                         triangular_backend="cublas", membership_normalized_gradients=False)
    model = PrefixLMForCausalLM(cfg).cuda()
    ids = torch.randint(257, (2, 7), device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        loss = model(ids, labels=ids).loss
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        wide = model.model(ids).last_hidden_state
        narrow = model.model(ids, width=2).last_hidden_state
        torch.testing.assert_close(wide[..., :128], narrow, rtol=1e-2, atol=1e-2)
