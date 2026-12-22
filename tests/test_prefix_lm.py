"""CPU and GPU checks against dense, per-width and token-by-token references."""
import copy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM, PrefixLMModel
from custom_models.prefix_lm.attnres import PrefixAttnRes
from custom_models.prefix_lm.layers import HierarchicalLayerNorm, PreLNBlock, TriangularLinear
from experiments.prefix_lm import costs


def tiny(**kwargs):
    opts = {
        "vocab_size": 31, "bos_token_id": 1, "eos_token_id": 2, "hidden_size": 12, "num_hidden_layers": 4,
        "num_attention_heads": 3, "max_position_embeddings": 32, "exit_depths": [2, 4], "loss_chunk_tokens": 4,
    }
    return PrefixLMConfig(**{**opts, **kwargs})


@pytest.fixture(autouse=True)
def rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


def cache_of(output):
    return output.cache if hasattr(output, "cache") else output.past_key_values


def with_queries(model):
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrefixAttnRes):
                module.query.normal_(std=0.2)
    return model


@pytest.mark.parametrize("bias", [True, False])
def test_packed_projections(bias):
    proj = TriangularLinear(3, 4, 7, bias=bias).double()
    x = torch.randn(2, 5, 12, dtype=torch.double, requires_grad=True)
    dense = torch.randn(21, 12, dtype=x.dtype, requires_grad=True)
    mask = torch.arange(21)[:, None] // 7 >= torch.arange(12) // 4
    with torch.no_grad():
        proj.weight.copy_(dense[mask].view_as(proj.weight))
        if bias:
            proj.bias.normal_()
    y = proj(x)
    ref = F.linear(x, dense * mask, proj.bias.flatten() if bias else None)
    torch.testing.assert_close(y, ref)
    for i in range(3):
        u = x[..., :(i + 1) * 4]
        torch.testing.assert_close(proj(u), ref[..., :(i + 1) * 7])
        torch.testing.assert_close(proj.row(u, i), ref[..., i * 7:(i + 1) * 7])
    dy = torch.randn_like(y)
    dx, dw = torch.autograd.grad(y, (x, proj.weight), dy)
    ref_dx, ref_dw = torch.autograd.grad(ref, (x, dense), dy)
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(dw, ref_dw[mask].view_as(dw))


@pytest.mark.parametrize("channels", [0, 6, 16])
def test_reject_invalid_projection_width(channels):
    with pytest.raises(ValueError, match="active input blocks"):
        TriangularLinear(3, 4, 7)(torch.empty(3, channels))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("in_block,out_block,k,tokens,bias", [
    (64, 192, 12, 129, True),   # QKV, partial final token tile
    (64, 64, 3, 1, False),      # one-token decode at a narrow width
    (64, 64, 1, 13, True),      # minimum width
    (64, 256, 5, 64, False),    # MLP up
    (256, 64, 12, 128, True),   # MLP down
])
def test_packed_cuda_forward_backward(dtype, in_block, out_block, k, tokens, bias):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    pytest.importorskip("triton")
    layer = TriangularLinear(12, in_block, out_block, bias).cuda()
    if bias:
        with torch.no_grad():
            layer.bias.normal_()
    # Use a non-contiguous input and gradient. Compare against one dense
    # reference with the same rounded operands and FP32 accumulation.
    x = torch.randn(1, tokens, k * in_block + 1, device="cuda")[..., :-1].requires_grad_()
    grad = torch.randn(1, tokens, k * out_block * 2, device="cuda", dtype=dtype)[..., ::2]
    from custom_models.prefix_lm import fused_linear

    with patch.object(fused_linear, "packed_linear", wraps=fused_linear.packed_linear) as launch:
        with torch.autocast("cuda", dtype):
            y = layer(x)
        launch.assert_called_once()
    assert y.dtype == dtype
    params = (x, *layer.parameters())
    actual_grads = torch.autograd.grad(y, params, grad)

    row = torch.arange(k * out_block, device="cuda")[:, None] // out_block
    col = torch.arange(k * in_block, device="cuda") // in_block
    dense = x.new_zeros(k * out_block, k * in_block).masked_scatter(row >= col, layer.weight)
    b = layer.bias[:k].flatten().to(dtype).float() if bias else None
    expected = F.linear(x.to(dtype).float(), dense.to(dtype).float(), b)
    ref_grads = torch.autograd.grad(expected, params, grad.float())
    tolerance = torch.finfo(dtype).eps
    torch.testing.assert_close(y.float(), expected, rtol=tolerance, atol=5e-5)
    for got, ref in zip(actual_grads, ref_grads):
        torch.testing.assert_close(got, ref, rtol=2 * tolerance, atol=5e-4)
    assert actual_grads[1][k * (k + 1) // 2:].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("in_block,out_block", [(64, 192), (64, 64), (64, 256), (256, 64)])
@torch.inference_mode()
def test_packed_cuda_all_widths(in_block, out_block):
    pytest.importorskip("triton")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    projection = TriangularLinear(12, in_block, out_block).cuda()
    x = torch.randn(2, 19, 12 * in_block, device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        full = projection(x)
        for k in range(1, 13):
            active = projection(x[..., :k * in_block])
            torch.testing.assert_close(active, full[..., :k * out_block], rtol=0, atol=0)


def test_hierarchical_norm():
    norm = HierarchicalLayerNorm(tiny()).double()
    x = torch.randn(3, 5, 12, dtype=torch.double, requires_grad=True)
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    ref = torch.cat([
        F.layer_norm(x[..., :h], (h,), norm.weight[:h], norm.bias[:h], norm.eps)[..., -4:]
        for h in (4, 8, 12)
    ], -1)
    torch.testing.assert_close(norm(x), ref)
    torch.testing.assert_close(torch.autograd.grad(norm(x).sum(), x)[0], torch.autograd.grad(ref.sum(), x)[0])


def test_attnres_prefix_softmax():
    reader = PrefixAttnRes(tiny()).double()
    values = torch.randn(5, 2, 7, 12, dtype=torch.double, requires_grad=True)
    torch.testing.assert_close(reader(values.unbind()), values.mean(0))
    with_queries(reader)
    parts = []
    for h in (4, 8, 12):
        v = values[..., :h]
        keys = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + reader.eps)
        alpha = (keys * reader.query.flatten()[:h]).sum(-1, keepdim=True).softmax(0)
        parts.append((alpha * v[..., -4:]).sum(0))
    y, ref = reader(values.unbind()), torch.cat(parts, -1)
    torch.testing.assert_close(y, ref)
    for a, b in zip(torch.autograd.grad(y.sum(), (values, reader.query)),
                    torch.autograd.grad(ref.sum(), (values, reader.query))):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("mode,group", [("add", 1), ("attnres", 1), ("attnres", 6)])
@torch.no_grad()
def test_fixed_exits_causality_and_cache(mode, group):
    config = tiny(residual_mode=mode, attnres_group_sublayers=group, exit_depths=[1, 2, 3, 4])
    model = with_queries(PrefixLMForCausalLM(config)).eval()
    ids = torch.randint(0, 31, (2, 7))
    full = model(ids, return_all_logits=True, output_hidden_states=True, use_cache=True)
    assert len(full.exit_logits) == 12
    for (width, depth), logits in full.exit_logits.items():
        fixed = model(ids, width=width, depth=depth, output_hidden_states=True, use_cache=True)
        torch.testing.assert_close(fixed.logits, logits)
        for i in range(depth):
            torch.testing.assert_close(fixed.hidden_states[i], full.hidden_states[i][..., :4 * width])
            for cached, ref in zip(cache_of(fixed)[i], cache_of(full)[i]):
                torch.testing.assert_close(cached, ref[:, :width])
        expected = full.hidden_states[depth][..., :4 * width]
        if depth < 4:
            expected = model.model.norm(expected)
        torch.testing.assert_close(fixed.hidden_states[-1], expected)
    for past, size in [(3, 1), (3, 4)]:
        prefix = model(ids[:, :past], use_cache=True, width=2, depth=3)
        decoded = model(ids[:, past:past + size], use_cache=True, past_key_values=cache_of(prefix), width=2, depth=3)
        assert cache_of(decoded)[0][0].shape == (2, 2, past + size, 4)
        torch.testing.assert_close(prefix.logits, full.exit_logits[2, 3][:, :past])
        torch.testing.assert_close(decoded.logits, full.exit_logits[2, 3][:, past:past + size])
        with pytest.raises(ValueError, match="Changing cache"):
            model(ids[:, -1:], past_key_values=cache_of(prefix), width=3, depth=3)


def test_no_attnres_work_on_additive_path():
    add = PrefixLMForCausalLM(tiny())
    assert all(type(layer) is PreLNBlock for layer in add.model.layers)
    assert all(not isinstance(m, PrefixAttnRes) for m in add.modules())
    torch.manual_seed(42)
    grouped = PrefixLMForCausalLM(tiny(residual_mode="attnres", attnres_group_sublayers=6))
    for key, value in add.state_dict().items():
        torch.testing.assert_close(value, grouped.state_dict()[key])
    readers = [m for m in grouped.modules() if isinstance(m, PrefixAttnRes)]
    assert len(readers) == 8 and all(m.query.shape == (3, 4) for m in readers)
    calls = []
    for m in readers:
        m.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
    grouped(torch.ones((1, 3), dtype=torch.long), return_all_logits=True)
    # Includes two read-only exit probes after contributions 4 and 8.
    assert calls == [2, 2, 2, 2, 2, 2, 2, 3, 3]


@pytest.mark.parametrize("objective,widths,mode", [
    ("hsd", [1, 2, 3], "add"), ("hsd", [1, 3], "attnres"),
    ("cross_entropy", [1, 2, 3], "attnres"), ("cross_entropy", [2], "add"),
])
def test_tiled_training_vs_independent_exits(objective, widths, mode):
    c = tiny(loss_type=objective, exit_widths=widths, residual_mode=mode)
    trained = with_queries(PrefixLMForCausalLM(c).double())
    ref = copy.deepcopy(trained)
    ids = torch.randint(0, 31, (2, 8))
    labels = ids.clone()
    labels[0, 1:4] = -100
    output = trained(ids, labels=labels)
    assert output.logits is None
    output.loss.backward()
    y = labels[:, 1:]
    valid = y.ne(-100)
    expected = 0
    for d in c.exit_depths:
        logits = [ref(ids, width=k, depth=d).logits[:, :-1][valid] for k in widths]
        terms = []
        for i, student in enumerate(logits):
            if objective == "hsd" and i < len(widths) - 1:
                teacher = logits[i + 1].detach().softmax(-1)
                terms.append(F.kl_div(student.log_softmax(-1), teacher, reduction="batchmean"))
            else:
                terms.append(F.cross_entropy(student, y[valid]))
        expected = expected + sum(terms) * (d / (sum(c.exit_depths) * len(widths)))
    expected.backward()
    torch.testing.assert_close(output.loss, expected, atol=1e-11, rtol=1e-9)
    for (name, p), q in zip(trained.named_parameters(), ref.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-8, msg=name)


def test_ignore_all_and_single_token():
    model = PrefixLMForCausalLM(tiny())
    for length in [1, 6]:
        ids = torch.ones(2, length, dtype=torch.long)
        loss = model(ids, labels=torch.full_like(ids, -100)).loss
        loss.backward()
        assert loss.item() == 0
        assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.parameters())


def test_mng_after_accumulation():
    model = PrefixLMForCausalLM(tiny(residual_mode="attnres"))
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    model.normalize_gradients_()
    a = torch.tensor([1., 1.5, 3.])
    block = model.model.layers[0]
    torch.testing.assert_close(block.mlp.down.weight.grad[:, 0], a.repeat_interleave(torch.arange(1, 4)))
    torch.testing.assert_close(block.mlp.up.bias.grad[:, 0], a)
    torch.testing.assert_close(model.model.q_out.query.grad[:, 0], a)
    torch.testing.assert_close(model.model.norm.weight.grad, a.repeat_interleave(4))
    for table in (model.model.embeddings, model.lm_head, model.model.position_embeddings):
        torch.testing.assert_close(table.weight.grad[0], a.repeat_interleave(4))


def test_mng_is_identity_for_a_single_supervised_width():
    model = PrefixLMForCausalLM(tiny(exit_widths=[3]))
    ids = torch.randint(0, 31, (2, 8))
    model(ids, labels=ids).loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.normalize_gradients_()
    for p, before in zip(model.parameters(), grads, strict=True):
        torch.testing.assert_close(p.grad, before, rtol=0, atol=0)


def test_mng_adamw_cancellation_depends_on_epsilon_and_clipping():
    # The same two gradients move their mass from the last block to the first.
    # MNG is constant per coordinate, but the global clipping factor can vary.
    def replay(enabled, eps=0.0, clip=False, magnitude=1.0):
        model = PrefixLMForCausalLM(tiny(membership_normalized_gradients=enabled)).double()
        weight = model.model.norm.weight
        optimizer = torch.optim.AdamW([weight], lr=0.0041, betas=(0.9, 0.95), eps=eps)
        for blocks in ([1., 1., 4.], [4., 1., 1.]):
            weight.grad = weight.new_tensor(blocks).repeat_interleave(4) * magnitude
            model.normalize_gradients_()
            if clip:
                torch.nn.utils.clip_grad_norm_([weight], 1.0)
            optimizer.step()
        return weight.detach()

    torch.testing.assert_close(replay(True), replay(False), rtol=0, atol=1e-14)
    for options in ({"clip": True}, {"eps": 1e-8, "magnitude": 1e-8}):
        assert not torch.allclose(replay(True, **options), replay(False, **options))


@pytest.mark.parametrize("base_depth", [None, 2])
@pytest.mark.parametrize("depth", [2, 4])
@torch.inference_mode()
def test_progressive_cache_with_skipped_tokens(depth, base_depth):
    model = PrefixLMForCausalLM(tiny(completep_base_depth=base_depth)).eval().double()
    decoder = model.progressive_decoder(depth)
    ids = torch.randint(0, 31, (2, 11))
    for start, end, widths in [(0, 4, [1, 2]), (4, 5, [1]), (5, 7, [2, 3]), (7, 8, [1]), (8, 10, [1, 3])]:
        for i, k in enumerate(widths):
            prev = decoder.lengths.copy()
            logits = decoder.append(ids[:, start:end], k) if i == 0 else decoder.widen(k)
            ref = model(ids[:, :end], width=k, depth=depth, use_cache=True, logits_to_keep=1)
            torch.testing.assert_close(logits, ref.logits[:, -1], atol=1e-10, rtol=1e-8)
            assert decoder.lengths == [end] * k + prev[k:]
            for r in range(k):
                for layer_idx, (key, value) in enumerate(cache_of(ref)):
                    torch.testing.assert_close(decoder.buffers[r][layer_idx, "key"][:, :end], key[:, r])
                    torch.testing.assert_close(decoder.buffers[r][layer_idx, "value"][:, :end], value[:, r])
    probs = decoder.cascade(ids[:, -1:], accept=lambda z: decoder.width == 2)
    torch.testing.assert_close(probs, model(ids, width=2, depth=depth).logits[:, -1].softmax(-1))


def test_segment_and_padding_boundaries():
    model = PrefixLMForCausalLM(tiny()).eval()
    ids = torch.randint(0, 31, (1, 8))
    a = model(ids[:, :3], labels=ids[:, :3])
    b = model(ids[:, 3:], labels=ids[:, 3:])
    packed = model(ids, labels=ids, cu_seqlens=torch.tensor([0, 3, 8], dtype=torch.int32))
    torch.testing.assert_close(packed.logits, torch.cat([a.logits, b.logits], 1))
    torch.testing.assert_close(packed.loss, (2 * a.loss + 4 * b.loss) / 6)
    padded = model(ids, labels=ids, attention_mask=torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]]))
    torch.testing.assert_close(padded.logits[:, 3:], b.logits)
    torch.testing.assert_close(padded.loss, b.loss)


def test_meta_init_registration_save_reload_and_generate(tmp_path):
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(tiny())
        model.apply(lambda m: setattr(m, "_is_hf_initialized", False))
    model.to_empty(device="cpu")
    model.post_init()
    model.eval()
    assert model.model.embeddings.weight is model.lm_head.weight
    assert isinstance(AutoModel.from_config(model.config), PrefixLMModel)
    assert model.model.norm.weight.eq(1).all() and model.model.layers[0].attn.qkv.bias.eq(0).all()
    ids = torch.tensor([[3, 4, 5]])
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert restored.model.embeddings.weight is restored.lm_head.weight
    torch.testing.assert_close(restored(ids).logits, model(ids).logits)
    kwargs = {"max_new_tokens": 3, "width": 2, "depth": 2, "pad_token_id": 0, "do_sample": False}
    cached = restored.generate(ids, use_cache=True, **kwargs)
    torch.testing.assert_close(cached, restored.generate(ids, use_cache=False, **kwargs))


@pytest.mark.parametrize("variant", ["add", "full", "block6"])
def test_configs_and_flame_flops(variant):
    config = "gpt2_small_preln.json" if variant == "add" else "gpt2_small.json"
    c = AutoConfig.from_pretrained(Path(__file__).parents[1] / "configs" / "prefix_lm" / config)
    if variant == "block6":
        c.attnres_group_sublayers = 6
    assert c.residual_mode == ("add" if variant == "add" else "attnres")
    if variant == "add":
        assert c.exit_depths == [12] and c.membership_normalized_gradients and c.loss_type == "hsd"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(c)
    row = costs.cost(12, 12, variant, c.exit_depths)
    assert c.training_flops_per_token(1024) == 3 * row["total_flops"]
    assert sum(p.numel() for p in model.parameters()) == row["active_nonembedding_params"] + (50257 + 1024) * 768


@pytest.mark.parametrize("overrides", [
    {"hidden_size": 13}, {"exit_depths": []}, {"exit_widths": [3, 2]}, {"exit_widths": [4]},
    {"residual_mode": "other"}, {"loss_type": "other"}, {"classifier_backend": "other"},
    {"completep_base_depth": 0}, {"completep_base_depth": True}, {"completep_base_depth": 1.5},
    {"completep_base_depth": 3, "residual_mode": "attnres"},
])
def test_invalid_config(overrides):
    with pytest.raises(ValueError):
        tiny(**overrides)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("objective", ["hsd", "cross_entropy"])
def test_fused_classifier_matches_torch(objective):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    pytest.importorskip("triton")
    from custom_models.prefix_lm.readout import prefix_loss

    k, block, vocab = 12, 64, 50257
    x = torch.randn((2, 7, k * block), device="cuda", requires_grad=True)
    weight = (torch.randn((vocab, k * block), device="cuda") * 0.02).requires_grad_()
    labels = torch.randint(0, vocab, (2, 6), device="cuda")
    labels[0, 0] = -100
    labels[1, -1] = vocab - 1

    def run(fuse):
        with torch.autocast("cuda", torch.bfloat16):
            loss = prefix_loss([x], weight, labels, list(range(1, k + 1)), [12], objective, 9, fuse)
        return loss, *torch.autograd.grad(loss, (x, weight))

    reference, *expected = run(False)
    result, *got = run(True)
    torch.testing.assert_close(result, reference, atol=2e-6, rtol=1e-5)
    for a, b in zip(got, expected):
        # The two BMM paths can use different reductions and round to BF16.
        assert (a - b).norm() < b.norm() * 0.006


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backend", ["auto", "parallel"])
def test_streaming_joint_ce(backend):
    """All 48 exits, repeated targets, partial token/vocabulary tiles and a masked tail."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    pytest.importorskip("triton")
    from custom_models.prefix_lm import fused_classifier
    from custom_models.prefix_lm.readout import prefix_loss

    depths, widths = [3, 6, 9, 12], list(range(1, 13))
    h, vocab = 768, 8192 + 73
    states = [torch.randn(2, 35, h, device="cuda", requires_grad=True) for _ in depths]
    # Also exercise the inactive suffix of a larger tied table.
    weight = (torch.randn(vocab, h + 64, device="cuda") * 0.02).requires_grad_()
    targets = torch.randint(vocab, (2, 34), device="cuda")
    targets[:, 0] = vocab - 1
    targets[0, 1:3] = -100
    targets[1, -2:] = -100

    def run(name):
        with torch.autocast("cuda", torch.bfloat16):
            loss = prefix_loss(states, weight, targets, widths, depths, "cross_entropy", 65, backend=name)
        return loss, *torch.autograd.grad(loss * 0.37, (*states, weight))

    reference, *expected = run("bmm")
    with patch.object(fused_classifier, "streaming_ce", wraps=fused_classifier.streaming_ce) as kernel:
        actual, *got = run(backend)
    assert kernel.call_count == 2 * len(depths)
    assert all(call.args[-1] == (backend == "parallel") for call in kernel.call_args_list)
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
    for a, b in zip(got, expected):
        assert (a - b).norm() < b.norm() * 0.006
    assert got[-1][:, h:].count_nonzero() == 0
    for dx in got[:-1]:
        assert dx[:, :-1][targets == -100].count_nonzero() == 0
        assert dx[:, -1].count_nonzero() == 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        evaluated = prefix_loss(states, weight, targets, widths, depths, "cross_entropy", 65, backend=backend)
    torch.testing.assert_close(evaluated, actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_joint_classifier_peak_memory():
    """Even including both gradients, use less than one depth's BF16 increments."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    pytest.importorskip("triton")
    from custom_models.prefix_lm.readout import prefix_loss

    k, tokens, vocab = 12, 512, 50257
    depths = [3, 6, 9, 12]
    states = [torch.randn(1, tokens + 1, k * 64, device="cuda", requires_grad=True) for _ in depths]
    weight = torch.empty(vocab, k * 64, device="cuda").normal_(std=0.02).requires_grad_()
    labels = torch.full((1, tokens), -100, device="cuda", dtype=torch.long)
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.autocast("cuda", torch.bfloat16):
        loss = prefix_loss(states, weight, labels, list(range(1, k + 1)), depths, "cross_entropy", tokens)
    loss.backward()
    assert torch.cuda.max_memory_allocated() - baseline < k * tokens * vocab * 2
    assert loss.item() == 0
    for x in (*states, weight):
        assert x.grad.count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode,group", [("add", 1), ("attnres", 1), ("attnres", 6)])
@torch.inference_mode()
def test_all_gpt2_exits(mode, group):
    cfg = PrefixLMConfig(exit_depths=[3, 6, 9, 12], residual_mode=mode, attnres_group_sublayers=group)
    model = with_queries(PrefixLMForCausalLM(cfg)).cuda().eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 8), device="cuda")
    all_exits = model(ids, return_all_logits=True, logits_to_keep=1, use_cache=True)
    assert len(all_exits.exit_logits) == 48
    for (k, d), logits in all_exits.exit_logits.items():
        fixed = model(ids, width=k, depth=d, logits_to_keep=1, use_cache=True)
        torch.testing.assert_close(fixed.logits, logits, atol=1e-5, rtol=1e-4)
        for i, (key, value) in enumerate(cache_of(fixed)):
            k_ref, v_ref = cache_of(all_exits)[i]
            torch.testing.assert_close(key, k_ref[:, :k], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(value, v_ref[:, :k], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("depth", [3, 6, 9, 12])
def test_completep_depth_scaling(depth, tmp_path):
    config = tiny(num_hidden_layers=depth, exit_depths=[3], completep_base_depth=3)
    config.save_pretrained(tmp_path)
    model = PrefixLMForCausalLM(AutoConfig.from_pretrained(tmp_path)).double()
    factor = 3 / depth
    assert model.config.residual_scale == factor
    ids = torch.randint(0, 31, (2, 8))
    # Reading an early exit must use the same physical-depth scale as the full pass.
    expected = model.model.embeddings(ids) + model.model.position_embeddings(torch.arange(8))
    for index, block in enumerate(model.model.layers, start=1):
        update, _ = block.attn(block.attn_norm(expected), None, None, False)
        expected = expected + factor * update
        expected = expected + factor * block.mlp(block.mlp_norm(expected))
        if index == 3:
            torch.testing.assert_close(model.model(ids, depth=3).last_hidden_state, model.model.norm(expected))
    logits = model.lm_head(model.model.norm(expected))
    reference = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].flatten())
    actual = model(ids, labels=ids, width=3, depth=depth).loss
    torch.testing.assert_close(actual, reference)
    gradients = torch.autograd.grad(reference, tuple(model.parameters()))
    actual.backward()
    for param, grad in zip(model.parameters(), gradients):
        torch.testing.assert_close(param.grad, grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, eps=1e-8, weight_decay=0.1)
    model.configure_depth_optimizer(optimizer)
    groups = {p: g for g in optimizer.param_groups for p in g["params"]}
    assert len(optimizer.param_groups) == (1 if depth == 3 else 2)
    assert len(groups) == len(list(model.parameters())) == sum(len(g["params"]) for g in optimizer.param_groups)
    for name, p in model.named_parameters():
        assert groups[p]["lr"] == 0.001 and groups[p]["weight_decay"] == 0.1
        assert groups[p]["eps"] == 1e-8 * (factor if name.startswith("model.layers.") else 1.0)
    optimizer.step()
    assert torch.isfinite(model(ids).logits).all()


def test_preln_compiles_to_the_plain_additive_graph():
    """Changing residual families at construction must add zero tensor operations."""
    block = PrefixLMForCausalLM(tiny()).model.layers[0]
    x = torch.randn(2, 7, 12)

    def plain(x):
        attn, _ = block.attn(block.attn_norm(x), None, None, False)
        x = x + attn
        return x + block.mlp(block.mlp_norm(x))

    def selected(x):
        return block(x)[0]

    graphs = []

    def capture(gm, inputs):
        graphs.append([(node.op, node.target) for node in gm.graph.nodes if node.op.startswith("call")])
        return gm.forward

    expected = torch.compile(plain, backend=capture, fullgraph=True)(x)
    result = torch.compile(selected, backend=capture, fullgraph=True)(x)
    torch.testing.assert_close(result, expected)
    assert len(graphs) == 2 and graphs[0] == graphs[1]


@pytest.mark.parametrize("mode,group", [("add", 1), ("attnres", 1), ("attnres", 6)])
def test_compiled_backbone_with_twelve_layers(mode, group):
    # Full AttnRes grows past Dynamo's default eight-graph limit if a whole
    # block captures the tuple of earlier sources. Exercise all layers here.
    config = tiny(num_hidden_layers=12, exit_depths=[3, 6, 9, 12], residual_mode=mode, attnres_group_sublayers=group)
    ref = with_queries(PrefixLMForCausalLM(config))
    model = copy.deepcopy(ref)
    ids = torch.tensor([[4, 12, 7]])
    expected = ref(ids, labels=ids).loss
    expected.backward()
    with patch("torch.compile", partial(torch.compile, backend="eager")):
        model.compile_blocks()
    assert model.state_dict().keys() == ref.state_dict().keys()
    actual = model(ids, labels=ids).loss
    actual.backward()
    torch.testing.assert_close(actual, expected)
    for p, q in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
