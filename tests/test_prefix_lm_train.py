"""Check initialization, data order, validation and checkpoint behavior without the real corpus."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM
from experiments.prefix_lm import train
from prefix_lm_reference import reference


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("fp32", [False, True])
def test_attention_precision_preserves_mlp_autocast_and_checkpoint(tmp_path, fp32, device):
    config = PrefixLMConfig(hidden_size=64, num_attention_heads=1, num_hidden_layers=3, fp32_attention=fp32)
    assert ("fp32_attention" in config.to_dict()) == fp32
    config.save_pretrained(tmp_path)
    loaded = AutoConfig.from_pretrained(tmp_path)
    assert loaded.fp32_attention is fp32
    layer = AutoModelForCausalLM.from_config(loaded).model.layers[0].to(device)
    x = torch.randn(2, 8, 64, device=device, requires_grad=True)
    dtypes = []
    for module in (layer.attn.qkv, layer.attn.out, layer.mlp.up):
        module.register_forward_hook(lambda module, args, output: dtypes.append(output.dtype))
    with torch.autocast(device, torch.bfloat16):
        y, (k, v) = layer(x, use_cache=True)
    dtype = torch.float32 if fp32 else torch.bfloat16
    assert dtypes == [dtype, dtype, torch.bfloat16]
    assert k.dtype == v.dtype == dtype
    y.square().mean().backward()
    assert x.grad.isfinite().all() and layer.attn.qkv.weight.grad.isfinite().all()


def test_fp32_attention_progressive_cache():
    cfg = PrefixLMConfig(hidden_size=64, num_attention_heads=1, num_hidden_layers=3, fp32_attention=True)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.randint(0, 128, (2, 8))
    decoder = model.progressive_decoder()
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        ref = model(ids, logits_to_keep=1).logits[:, 0].float()
        actual = decoder.append(ids)
    assert decoder.buffers[0][0, "key"].dtype == torch.float32
    torch.testing.assert_close(actual, ref)


def test_attention_gradient_reference():
    q, k, v, grad = torch.randn(4, 2, 7, 8, dtype=torch.float64).unbind()
    q.requires_grad_()
    k.requires_grad_()
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = (out, *torch.autograd.grad(out, (q, k), grad))
    actual = reference(q, k, v, grad)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[2].sum(1), torch.zeros_like(k[:, 0]))


def test_validation_uses_only_pinned_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "LENGTH", 2)
    data = np.arange(train.VAL_ROWS + 8, dtype="<u2")
    path = tmp_path / "val.bin"
    np.repeat(data, 2).tofile(path)
    full = train.validation_batches(path)
    np.testing.assert_array_equal(full[:, :, 0].flatten(), data[:train.VAL_ROWS])


def test_individual_loader_seeks_in_replayed_order(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "LENGTH", 4)
    samples = np.arange(4 * 8393, dtype="<u2")
    samples.tofile(tmp_path / "train.bin")
    meta = {"train_file": "train.bin", "train_tokens": len(samples), "format": "headerless little-endian uint16"}
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(meta))
    steps = 30
    full = torch.cat(list(train.train_chunks(tmp_path, 42, steps, chunk_steps=11)))
    resumed = torch.cat(list(train.train_chunks(tmp_path, 42, steps, start=16, chunk_steps=4)))
    torch.testing.assert_close(resumed, full[16:])
    src = train.PackedSource("packed_bin", str(tmp_path), "train", 42)
    for rank in range(4):
        it = iter(train.PackedRows(src, 4, rank, 4, 0))
        expected = torch.stack([next(it)["input_ids"] for _ in range(steps * 64)])
        torch.testing.assert_close(full[:, rank::4].reshape(-1, 4), expected.int())


def test_individual_window_losses():
    cfg = train.trial_config(2, 3)
    cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 31, 1, 2
    model = AutoModelForCausalLM.from_config(cfg).eval()
    batches = torch.randint(0, cfg.vocab_size, (2, 4, 8))
    nll = train.validate_windows(model, batches)
    with torch.no_grad():
        expected = [model(ids, labels=ids).loss.item() for ids in batches]
    np.testing.assert_allclose(nll.reshape(-1, 4).mean(1) / 7, expected, atol=1e-6)


def test_individual_fork_only_changes_horizon(tmp_path):
    parent = {"individual": True, "steps": 9537, "lr": 0.001, "seed": 45, "schedule": {"warmup_steps": 500}}
    (tmp_path / "trial.json").write_text(json.dumps(parent))
    child = {**parent, "steps": 19073}
    assert train.fork_checkpoint(tmp_path, child) == (tmp_path / "step-8583.pt", 8583)
    with pytest.raises(ValueError, match="longer"):
        train.fork_checkpoint(tmp_path, parent)
    for override in ({"lr": 0.002}, {"seed": 46}, {"schedule": {"warmup_steps": 1000}}, {"fp32_attention": True}):
        with pytest.raises(ValueError, match="settings"):
            train.fork_checkpoint(tmp_path, {**child, **override})


@pytest.mark.parametrize("horizon,step", [(9537, 8583), (19073, 17166), (38147, 34332)])
def test_20b_cooldown_from_stable_state(tmp_path, horizon, step):
    record = dict(individual=True, steps=76294, seed=45, lr=0.0113, microbatch_size=64)
    (tmp_path / "trial.json").write_text(json.dumps(record))
    shorter = dict(record, steps=horizon)
    assert train.protected_steps(76294) == {8583, 17166, 34332}
    assert step == horizon - round(horizon * 0.1)
    assert train.fork_checkpoint(tmp_path, shorter, cooldown=True) == (tmp_path / f"step-{step}.pt", step)
    with pytest.raises(ValueError, match="shorter"):
        train.fork_checkpoint(tmp_path, record, cooldown=True)
    with pytest.raises(ValueError, match="settings"):
        train.fork_checkpoint(tmp_path, dict(shorter, lr=0.01), cooldown=True)
