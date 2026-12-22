"""Check initialization, data order, validation and checkpoint behavior without the real corpus."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM
from custom_models.prefix_lm.layers import TriangularLinear
from experiments.prefix_lm import tune_depth
from experiments.prefix_lm.check_attention_precision import reference


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("fp32", [False, True])
def test_attention_precision_preserves_mlp_autocast_and_checkpoint(tmp_path, fp32, device):
    config = tune_depth.trial_config(1, 3, "add", fp32_attention=fp32)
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
    cfg = tune_depth.trial_config(1, 3, "add", fp32_attention=True)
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


@pytest.mark.parametrize("all_widths,mng", [(False, False), (True, False), (True, True)])
def test_trial_validation_matches_independent_widths(all_widths, mng):
    config = tune_depth.trial_config(3, 3, "completep", all_widths=all_widths, mng=mng)
    assert config.exit_widths == ([1, 2, 3] if all_widths else [3])
    assert config.membership_normalized_gradients is mng
    config.vocab_size = 31
    config.bos_token_id, config.eos_token_id = 1, 2
    model = AutoModelForCausalLM.from_config(config).double().eval()
    batches = torch.randint(0, config.vocab_size, (2, 4, 8))
    scores = tune_depth.validate(model, batches)
    assert scores.shape == ((2, 3) if all_widths else (2,))
    with torch.no_grad():
        for i, ids in enumerate(batches):
            for j, width in enumerate(config.exit_widths):
                logits = model(ids, width=width).logits
                expected = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
                np.testing.assert_allclose(np.atleast_1d(scores[i])[j], expected.item(), atol=1e-10, rtol=0)


def test_screen_and_confirmation_partition_validation_only(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_depth, "LENGTH", 2)
    # Append sentinel rows where the reader must never look for validation.
    data = np.arange(tune_depth.VAL_ROWS + 8, dtype="<u2")
    path = tmp_path / "val.bin"
    np.repeat(data, 2).tofile(path)
    screen = tune_depth.validation_batches(path)
    confirm = tune_depth.validation_batches(path, confirm=True)
    full = tune_depth.validation_batches(path, full=True)
    assert screen.shape == (1024, 4, 2) and confirm.shape == (7168, 4, 2)
    rows = data[:tune_depth.VAL_ROWS]
    np.testing.assert_array_equal(full[:, :, 0].flatten(), rows)
    np.testing.assert_array_equal(screen[:, :, 0].flatten(), rows[::8])
    np.testing.assert_array_equal(confirm[:, :, 0].flatten(), rows[rows % 8 != 0])
    with pytest.raises(ValueError, match="Choose"):
        tune_depth.validation_batches(path, confirm=True, full=True)


def test_individual_loader_seeks_in_replayed_order(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_depth, "LENGTH", 4)
    samples = np.arange(4 * 8393, dtype="<u2")
    samples.tofile(tmp_path / "train.bin")
    meta = {"train_file": "train.bin", "train_tokens": len(samples), "format": "headerless little-endian uint16"}
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(meta))
    steps = 30
    full = torch.cat(list(tune_depth.train_chunks(tmp_path, 42, steps, chunk_steps=11)))
    resumed = torch.cat(list(tune_depth.train_chunks(tmp_path, 42, steps, start=16, chunk_steps=4)))
    torch.testing.assert_close(resumed, full[16:])
    src = tune_depth.PackedSource("packed_bin", str(tmp_path), "train", 42)
    for rank in range(4):
        it = iter(tune_depth.PackedRows(src, 4, rank, 4, 0))
        expected = torch.stack([next(it)["input_ids"] for _ in range(steps * 64)])
        torch.testing.assert_close(full[:, rank::4].reshape(-1, 4), expected.int())


def test_individual_window_losses():
    cfg = tune_depth.trial_config(2, 3, "add")
    cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 31, 1, 2
    model = AutoModelForCausalLM.from_config(cfg).eval()
    batches = torch.randint(0, cfg.vocab_size, (2, 4, 8))
    nll = tune_depth.validate_windows(model, batches)
    with torch.no_grad():
        expected = [model(ids, labels=ids).loss.item() for ids in batches]
    np.testing.assert_allclose(nll.reshape(-1, 4).mean(1) / 7, expected, atol=1e-6)


def test_individual_fork_only_changes_horizon(tmp_path):
    parent = {"individual": True, "steps": 9537, "lr": 0.001, "seed": 45, "schedule": {"warmup_steps": 500}}
    (tmp_path / "trial.json").write_text(json.dumps(parent))
    child = {**parent, "steps": 19073}
    assert tune_depth.fork_checkpoint(tmp_path, child) == (tmp_path / "step-8583.pt", 8583)
    with pytest.raises(ValueError, match="longer"):
        tune_depth.fork_checkpoint(tmp_path, parent)
    for override in ({"lr": 0.002}, {"seed": 46}, {"schedule": {"warmup_steps": 1000}}, {"fp32_attention": True}):
        with pytest.raises(ValueError, match="settings"):
            tune_depth.fork_checkpoint(tmp_path, {**child, **override})


@pytest.mark.parametrize("std", [0.01, 0.02, 0.04])
def test_row_initialization_changes_only_hidden_weights(std):
    def make(scale):
        torch.manual_seed(42)
        cfg = tune_depth.trial_config(3, 3, "add", row_init_std=scale)
        cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 127, 1, 2
        return PrefixLMForCausalLM(cfg)

    baseline, variant = make(None), make(std)
    assert variant.lm_head.weight is variant.model.embeddings.weight
    assert variant.config.row_init_std == std
    for (name, w), (other, v) in zip(baseline.named_parameters(), variant.named_parameters(), strict=True):
        assert name == other
        if isinstance(baseline.get_submodule(name.rsplit(".", 1)[0]), TriangularLinear) and name.endswith(".weight"):
            for r, (old, new) in enumerate(zip(w.split((1, 2, 3)), v.split((1, 2, 3))), 1):
                torch.testing.assert_close(new, old * (std / 0.02) * r**-0.5, atol=1e-8, rtol=1e-6)
        else:
            torch.testing.assert_close(w, v, atol=0, rtol=0)
    with pytest.raises(ValueError, match="row_init_std"):
        PrefixLMConfig(row_init_std=0)
