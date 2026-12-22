"""The model uses the same external CUDA attention package as FLA."""
import json
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM, attention
from custom_models.prefix_lm.modeling_prefix_lm import _attention_inputs
from experiments.prefix_lm.tune_depth import MicrobatchBackward, trial_backend

flash = pytest.mark.skipif(
    attention.flash_attn_func is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires external flash-attn on SM80+",
)


def test_backend_and_checkpoint_contract(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="attention_backend"):
        PrefixLMConfig(attention_backend="unknown")
    with pytest.raises(ValueError, match="fp32_attention"):
        PrefixLMConfig(fp32_attention=True, attention_backend="flash_attn")
    cfg = PrefixLMConfig(attention_backend="sdpa")
    cfg.save_pretrained(tmp_path)
    assert PrefixLMConfig.from_pretrained(tmp_path).attention_backend == "sdpa"
    assert attention.resolve_backend("auto", torch.device("cpu"), torch.bfloat16, 64) == "sdpa"
    (tmp_path / "trial.json").write_text(json.dumps({"lr": 0.0037}))
    assert trial_backend("auto", False, tmp_path) == "sdpa"
    with pytest.raises(ValueError, match="Checkpoint"):
        trial_backend("flash_attn", False, tmp_path)
    monkeypatch.setattr(attention, "flash_attn_func", None)
    assert trial_backend("auto", False, None) == "sdpa"
    with pytest.raises(ImportError, match="flash-attn"):
        trial_backend("flash_attn", False, None)


def test_packed_metadata_is_linear_in_tokens():
    ids = torch.zeros(1, 11, dtype=torch.long)
    offsets = torch.tensor([0, 4, 5, 11])
    positions, segments = _attention_inputs(ids, None, None, offsets, 0, flash_varlen=True)
    assert positions.tolist() == [0, 1, 2, 3, 0, 0, 1, 2, 3, 4, 5]
    assert isinstance(segments, attention.Segments)
    torch.testing.assert_close(segments.offsets, offsets.int())
    assert segments.max_length == ids.numel()
    for invalid in ([0, 4, 10], [1, 11], [0, 4, 3, 11]):
        with pytest.raises(RuntimeError, match="partition"):
            _attention_inputs(ids, None, None, torch.tensor(invalid), 0, flash_varlen=True)


@flash
@pytest.mark.parametrize("heads", [1, 6, 12])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("segmented", [False, True])
def test_flash_training_forward_backward(heads, dtype, segmented):
    torch.manual_seed(42)
    batch = 1 if segmented else 2
    x = torch.randn(batch, 129, heads, 3, 64, device="cuda", dtype=dtype, requires_grad=True)
    packed = x.transpose(2, 3)  # strided head-major storage, also for the last incomplete sequence tile
    cuts = torch.tensor([0, 1, 64, 129], dtype=torch.int32, device="cuda")
    segments = attention.Segments(cuts, 129) if segmented else None
    with patch.object(F, "scaled_dot_product_attention", side_effect=AssertionError("unexpected fallback")):
        out = attention.self_attention(packed, segments, "auto")
        dy = torch.randn_like(out)
        (grad,) = torch.autograd.grad(out, x, dy)
    reference = x.detach().double().requires_grad_()
    pieces = reference.split((1, 63, 65), dim=1) if segmented else [reference]
    results = []
    for part in pieces:
        q, k, v = part.transpose(1, 2).unbind(3)
        results.append(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2))
    expected = torch.cat(results, dim=1)
    (dref,) = torch.autograd.grad(expected, reference, dy.double())
    for got, ref in [(out, expected), *zip(grad.unbind(3), dref.unbind(3))]:
        assert (got.double() - ref).norm() / ref.norm() < (0.009 if dtype == torch.bfloat16 else 0.002)


@flash
@pytest.mark.parametrize("mode", ["add", "attnres"])
def test_flash_document_boundaries_and_caches(mode):
    torch.manual_seed(42)
    cfg = PrefixLMConfig(vocab_size=127, hidden_size=192, num_hidden_layers=2, num_attention_heads=3,
                         residual_mode=mode, attention_backend="flash_attn", exit_widths=[3])
    model = PrefixLMForCausalLM(cfg).cuda().eval()
    ids = torch.randint(127, (1, 17), device="cuda")
    offsets = torch.tensor([0, 7, 17], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16), patch.object(
        F, "scaled_dot_product_attention", side_effect=AssertionError("unexpected fallback"),
    ):
        packed = model(ids, cu_seqlens=offsets, labels=ids)
        first, second = (model(doc, labels=doc) for doc in ids.split([7, 10], dim=1))
        torch.testing.assert_close(packed.logits, torch.cat((first.logits, second.logits), 1), rtol=0.01, atol=0.005)
        torch.testing.assert_close(packed.loss, (6 * first.loss + 9 * second.loss) / 15, atol=1e-4, rtol=1e-4)
        expected = model(ids).logits
        result = model(ids[:, :10], use_cache=True)
        cache = getattr(result, "cache", getattr(result, "past_key_values", None))
        chunk = model(ids[:, 10:], past_key_values=cache, use_cache=True)
        torch.testing.assert_close(chunk.logits, expected[:, 10:], rtol=0.02, atol=0.007)
        if mode == "add":
            decoder = model.progressive_decoder()
            decoder.append(ids[:, :10], width=1)
            last = decoder.append(ids[:, 10:], width=3)
            torch.testing.assert_close(last, expected[:, -1].float(), rtol=0.02, atol=0.007)


@flash
def test_cuda_graph_accumulates_each_microbatch_once():
    torch.manual_seed(42)
    cfg = PrefixLMConfig(vocab_size=127, hidden_size=64, num_hidden_layers=1, num_attention_heads=1,
                         attention_backend="flash_attn", triangular_backend="cublas")
    model = PrefixLMForCausalLM(cfg).train().cuda()
    reference = PrefixLMForCausalLM(cfg).train().cuda()
    reference.load_state_dict(model.state_dict())
    captured, eager = MicrobatchBackward(model, True), MicrobatchBackward(reference)
    for _ in range(2):
        model.zero_grad(set_to_none=False)
        reference.zero_grad(set_to_none=True)
        for ids in torch.randint(127, (6, 2, 17), device="cuda"):
            torch.testing.assert_close(captured(ids, 6), eager(ids, 6))
        for p, ref in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, ref.grad, rtol=0.01, atol=1e-5)
            with torch.no_grad():
                ref.add_(ref.grad, alpha=-0.01)
                p.copy_(ref)
