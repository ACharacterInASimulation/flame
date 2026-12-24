"""Check the independent E0 recipe, including the width transfer path."""
import math

import pytest
import torch
from transformers import DynamicCache

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM
from custom_models.prefix_lm.attention import flash_attn_func
from custom_models.prefix_lm.modeling_prefix_lm import _attention_inputs
from custom_models.prefix_lm.rotary import rotary_tables, rotate_qk
from prefix_lm_reference import evaluate
from experiments.prefix_lm.train import (
    WINDOWS_PER_UPDATE, build_optimizer, microbatches, trial_config, update_digest,
)


@pytest.mark.parametrize("size", [32, 64, 128])
def test_e0_training_microbatches(size):
    batch = torch.arange(262144, dtype=torch.int32).view(64, 4, 1024)
    grouped = microbatches(batch, size)
    assert grouped.shape == (WINDOWS_PER_UPDATE // size, size, 1024)
    assert grouped.data_ptr() == batch.data_ptr()
    assert update_digest("", batch) == update_digest("", grouped)


def model_for(width, depth, std=0.02):
    torch.manual_seed(45)
    cfg = trial_config(width, depth, row_init_std=std)
    cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 257, 1, 2
    return PrefixLMForCausalLM(cfg)


@pytest.mark.parametrize("depth", [3, 6, 9, 12])
def test_e0_initialization(depth):
    model = model_for(3, depth, 0.03)
    cfg = model.config
    assert cfg.exit_widths == [3] and cfg.exit_depths == [depth]
    assert cfg.residual_scale == 1 and cfg.completep_base_depth is None
    assert cfg.loss_type == "cross_entropy" and not cfg.membership_normalized_gradients
    assert model.model.position_embeddings is None and cfg.position_embedding_type == "rope"
    assert model.lm_head.weight is model.model.embeddings.weight and model.lm_head.bias is None
    assert model.lm_head.weight.std().item() == pytest.approx(0.02, rel=0.02)
    assert torch.equal(model.lm_head.weight, model_for(3, depth, 0.01).lm_head.weight)
    for name, param in model.named_parameters():
        if name.endswith("bias"):
            assert torch.count_nonzero(param) == 0
        elif name.endswith("norm.weight"):
            assert (param == 1).all()
    assert cfg.init_reference_depth is None and cfg.output_init_scale == 1.0
    for name, factor in (("attn.qkv", 1), ("attn.out", 1), ("mlp.up", 1), ("mlp.down", 2)):
        modules = [layer.get_submodule(name) for layer in model.model.layers]
        assert all(m.init_gain == factor for m in modules)
        assert all(m.multiplier == (0.25 if name == "mlp.down" else 1) for m in modules)
        for r, row in enumerate(torch.stack([m.weight for m in modules]).split([1, 2, 3], dim=1), 1):
            assert row.std().item() == pytest.approx(0.03 * factor / math.sqrt(r), rel=0.035)


def test_e0_recipe_guardrails_and_roundtrip(tmp_path):
    cfg = trial_config(1, 3)
    assert cfg.position_embedding_type == "rope"
    assert cfg.row_init_std == 0.04 and cfg.residual_mode == "add"
    with pytest.raises(ValueError, match="row_init_std"):
        trial_config(1, 6, row_init_std=0)
    with pytest.raises(ValueError, match="even head"):
        PrefixLMConfig(num_attention_heads=1, hidden_size=3, position_embedding_type="rope")
    model = model_for(2, 3, 0.04).eval()
    ids = torch.randint(257, (1, 9))
    model.save_pretrained(tmp_path)
    restored = PrefixLMForCausalLM.from_pretrained(tmp_path).eval()
    assert restored.config.init_reference_depth is None and restored.config.row_init_std == 0.04
    assert restored.config.mu_elastic_hidden and restored.model.layers[0].mlp.down.multiplier == 0.25
    assert restored.lm_head.weight is restored.model.embeddings.weight
    torch.testing.assert_close(restored(ids).logits, model(ids).logits)
    # Disabling the width rule removes the FFN expansion factors.
    restored.config.mu_elastic_hidden = False
    init_only = PrefixLMForCausalLM(restored.config)
    assert init_only.model.layers[0].mlp.down.multiplier == 1
    assert init_only.model.layers[0].mlp.down.init_gain == 1


def test_six_layer_reference_initialization_is_unchanged():
    model = model_for(1, 6, 0.04)
    legacy = PrefixLMConfig.from_dict(model.config.to_dict(), init_reference_depth=6)
    torch.manual_seed(45)
    previous = PrefixLMForCausalLM(legacy)
    assert previous.config.init_reference_depth == 6
    torch.testing.assert_close(model.state_dict(), previous.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("width,depth", [(1, 6), (3, 3), (2, 12)])
def test_e0_every_gradient_against_complex_fp64_reference(width, depth):
    model = model_for(width, depth).double().train()
    # Nonzero bias detects multiplying the whole affine map by 1/4.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.down.bias.normal_(std=0.01)
    ids = torch.randint(257, (2, 11))
    labels = ids.clone()
    labels[0, 5] = -100
    expected = evaluate(model, ids, labels, "reference")
    actual = evaluate(model, ids, labels, "fp64")
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("width", [1, 3])
def test_independent_model_matches_one_exit_of_twelve_block_model(width):
    # Appendix C.5.2. Materializing only the active blocks must yield the same
    # objective and gradients as training that exit in the full architecture.
    full = model_for(12, 3).double().train()
    part = model_for(width, 3).double().train()
    params = dict(full.named_parameters())
    masks = {name: tuple(slice(n) for n in p.shape) for name, p in part.named_parameters()}
    with torch.no_grad():
        for name, p in part.named_parameters():
            p.copy_(params[name][masks[name]])
    ids = torch.randint(257, (2, 11))
    selected = full(ids, labels=ids, width=width).loss
    independent = part(ids, labels=ids).loss
    torch.testing.assert_close(selected, independent, atol=1e-12, rtol=1e-10)
    selected.backward()
    independent.backward()
    for name, p in part.named_parameters():
        grad = params[name].grad
        torch.testing.assert_close(p.grad, grad[masks[name]], atol=1e-12, rtol=1e-10)
        assert grad.count_nonzero() == grad[masks[name]].count_nonzero()


@torch.no_grad()
def test_e0_progressive_prefixes_cache_and_offsets():
    model = model_for(3, 3).eval().double()
    model.config.exit_widths = [1, 2, 3]
    ids = torch.randint(257, (2, 12))
    full = model(ids, return_all_logits=True, output_hidden_states=True)
    for width in range(1, 4):
        part = model(ids, width=width, output_hidden_states=True)
        torch.testing.assert_close(part.logits, full.exit_logits[width, 3])
        for short, wide in zip(part.hidden_states, full.hidden_states, strict=True):
            torch.testing.assert_close(short, wide[..., :64 * width])
    decoder = model.progressive_decoder()
    decoder.append(ids[:, :5], width=2)
    decoder.append(ids[:, 5:8], width=1)
    decoder.append(ids[:, 8:], width=1)
    torch.testing.assert_close(decoder.widen(3), full.logits[:, -1])
    cache = DynamicCache()
    model(ids[:, :7], past_key_values=cache, use_cache=True)
    with pytest.raises(ValueError, match="cache width"):
        model(ids[:, 7:], width=2, past_key_values=cache, use_cache=True)
    out = model(ids[:, 7:], past_key_values=cache, use_cache=True)
    torch.testing.assert_close(out.logits, full.logits[:, 7:])
    positions = torch.arange(12)[None] + torch.tensor([[3], [11]])
    torch.testing.assert_close(model(ids, position_ids=positions).logits, full.logits)


def test_padded_packed_positions_and_labels():
    model = model_for(2, 3).double().eval()
    ids = torch.randint(257, (1, 10))
    offsets = torch.tensor([0, 4, 10])
    live = torch.tensor([[0, 1, 1, 1, 0, 0, 1, 1, 1, 1]], dtype=torch.bool)
    pos, _ = _attention_inputs(ids, None, live, offsets, 0)
    assert pos.tolist() == [[0, 0, 1, 2, 0, 0, 0, 1, 2, 3]]
    output = model(ids, labels=ids, attention_mask=live, cu_seqlens=offsets)
    a, b = ids[:, 1:4], ids[:, 6:]
    expected = (2 * model(a, labels=a).loss + 3 * model(b, labels=b).loss) / 5
    torch.testing.assert_close(output.loss, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("width", [1, 3])
def test_e0_adamw_updates_rows_after_clipping(width):
    model = model_for(width, 3).double()
    opt = dict(beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1)
    lr = 0.001
    optimizer = build_optimizer(model, lr, opt, fused=False)
    assert len(optimizer.param_groups) == width
    theta = model.model.layers[0].mlp.down.weight
    embed = model.lm_head.weight
    rows = torch.arange(1, width + 1, dtype=theta.dtype)
    r = rows.repeat_interleave(rows.long())[:, None]
    for param, factor in [(theta, r), (embed, 1)]:
        m, v, ref = 0, 0, param.detach().clone()
        for step in range(1, 4):
            model.zero_grad(set_to_none=True)
            param.grad = torch.randn_like(param)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            m = 0.9 * m + 0.1 * param.grad
            v = 0.95 * v + 0.05 * param.grad.square()
            delta = (m / (1 - 0.9**step)) / ((v / (1 - 0.95**step)).sqrt() + 1e-8)
            ref = (1 - lr * 0.1) * ref - (lr / factor) * delta
            optimizer.step()
            torch.testing.assert_close(param, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fla_rotary_with_strided_heads_and_noncontiguous_grad(dtype):
    torch.manual_seed(45)
    qkv = torch.randn(2, 131, 3, 3, 64, device="cuda", dtype=dtype).transpose(2, 3).requires_grad_()
    c, s = rotary_tables(torch.arange(131, device="cuda"), 64, 10000, dtype)
    out = rotate_qk(qkv, (c, s))
    q, k, v = qkv.double().unbind(2)

    def rotate(z):
        a, b = z.chunk(2, dim=-1)
        cos, sin = c.double()[:, None], s.double()[:, None]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    ref = torch.stack((rotate(q), rotate(k), v), dim=2)
    dy = torch.randn_like(qkv)
    grad, = torch.autograd.grad(out, qkv, dy)
    expected, = torch.autograd.grad(ref, qkv, dy.double())
    for a, b in ((out, ref), (grad, expected)):
        assert (a.double() - b).norm() / b.norm() < (0.004 if dtype == torch.bfloat16 else 1e-6)
        assert torch.equal(a[:, :, 2], b[:, :, 2].to(dtype))


@pytest.mark.skipif(flash_attn_func is None or not torch.cuda.is_available()
                    or torch.cuda.get_device_capability()[0] < 8, reason="requires flash-attn on SM80+")
def test_rope_varlen_flash_matches_individual_documents():
    model = model_for(2, 3).cuda().train()
    ids = torch.randint(257, (1, 31), device="cuda")
    offsets = torch.tensor([0, 1, 12, 31], device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        packed = model(ids, cu_seqlens=offsets, labels=ids).loss
        _, a, b = ids.split([1, 11, 19], dim=1)
        separate = (10 * model(a, labels=a).loss + 18 * model(b, labels=b).loss) / 28
    torch.testing.assert_close(packed, separate, atol=0.002, rtol=0)
    for loss in (packed, separate):
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        if loss is packed:
            expected = grad
        else:
            assert (expected - grad).norm() / expected.norm() < 0.02
        model.zero_grad()
