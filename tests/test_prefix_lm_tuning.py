"""Check the tuning split and paired comparisons without using the real corpus."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from experiments.prefix_lm import tune_depth
from experiments.prefix_lm.check_attention_precision import reference
from experiments.prefix_lm.compare_trials import compare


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
    parent = {"individual": True, "steps": 9537, "lr": 0.0037, "seed": 42, "schedule": {"warmup_steps": 500}}
    (tmp_path / "trial.json").write_text(json.dumps(parent))
    child = {**parent, "steps": 19073}
    assert tune_depth.fork_checkpoint(tmp_path, child) == (tmp_path / "step-8583.pt", 8583)
    with pytest.raises(ValueError, match="longer"):
        tune_depth.fork_checkpoint(tmp_path, parent)
    for override in ({"lr": 0.0041}, {"seed": 43}, {"schedule": {"warmup_steps": 1000}}, {"fp32_attention": True}):
        with pytest.raises(ValueError, match="settings"):
            tune_depth.fork_checkpoint(tmp_path, {**child, **override})


def trial(tmp_path, seed, lr, scores, **changes):
    path = tmp_path / f"{seed}-{lr}-{changes.get('residual', 'completep')}"
    path.mkdir()
    meta = {
        "seed": seed, "lr": lr, "width": 6, "depth": 3, "residual": "completep", "steps": 1144,
        "params": 22804224, "scale": 1, "adam_eps": [1e-8], "schedule": {"warmup_steps": 60},
        "optimizer": {"lr": lr, "weight_decay": 0.1, "eps": 1e-8}, "manifest_sha256": "manifest",
        "train_sha256": str(seed), "val_sha256": "validation", "input_tokens": 299892736,
        "validation_targets": len(scores) * 4 * 1023, **changes,
    }
    (path / "trial.json").write_text(json.dumps(meta))
    np.save(path / "val_ce.npy", scores)
    return path


def test_paired_seeds_share_validation_resamples(tmp_path):
    # Opposite effects in every validation block must also cancel in every resample.
    uneven = np.repeat(np.arange(128), 56)
    fixed = np.full_like(uneven, 60)
    pairs = [(trial(tmp_path, seed, 0.0041, a), trial(tmp_path, seed, 0.0037, b))
             for seed, a, b in [(43, uneven, fixed), (44, fixed, uneven)]]
    result = compare(pairs)
    assert result[43][0] == 3.5 and result[44][0] == -3.5
    assert result["mean"] == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="Duplicate"):
        compare([pairs[0], pairs[0]])


def test_avoid_confounding_attention_precision_and_lr(tmp_path):
    scores = np.ones(1024)
    original = trial(tmp_path, 42, 0.0037, scores)
    mixed = trial(tmp_path, 42, 0.0024, scores, fp32_attention=True)
    with pytest.raises(ValueError, match="precision"):
        compare([(original, mixed)])


@pytest.mark.parametrize("key", ["train_sha256", "val_sha256", "schedule"])
def test_reject_mismatched_trials(tmp_path, key):
    scores = np.ones(1024)
    a = trial(tmp_path, 42, 0.0041, scores)
    b = trial(tmp_path, 42, 0.0037, scores, **{key: "different"})
    with pytest.raises(ValueError, match=key):
        compare([(a, b)])


def test_completep_comparison_is_explicit_and_matched(tmp_path):
    scores = np.ones(7168)
    plain = trial(tmp_path, 43, 0.0037, scores, depth=6, residual="add")
    scaled = trial(tmp_path, 43, 0.0037, scores * 0.75, depth=6, scale=0.5, adam_eps=[1e-8, 5e-9])
    assert compare([(plain, scaled)], completep=True)[43] == (0.25, 0.25, 0.25)
    with pytest.raises(ValueError, match="residual"):
        compare([(plain, scaled)])
    with pytest.raises(ValueError, match="pre-LN first"):
        compare([(scaled, plain)], completep=True)
    other_lr = trial(tmp_path, 43, 0.0041, scores, depth=6, scale=0.5, adam_eps=[1e-8, 5e-9])
    with pytest.raises(ValueError, match="learning rate"):
        compare([(plain, other_lr)], completep=True)
    for override in ({"scale": 1.0}, {"adam_eps": [1e-8]}):
        meta = json.loads((scaled / "trial.json").read_text())
        (scaled / "trial.json").write_text(json.dumps({**meta, **override}))
        with pytest.raises(ValueError, match="epsilon"):
            compare([(plain, scaled)], completep=True)
        (scaled / "trial.json").write_text(json.dumps(meta))


def test_individual_paired_blocks(tmp_path):
    from experiments.prefix_lm.compare_trials import paired_blocks

    scores = np.repeat(np.arange(1024), 8)
    a = trial(tmp_path, 42, 0.0037, scores, individual=True, train_sha256=None)
    b = trial(tmp_path, 42, 0.0041, np.zeros_like(scores), individual=True, train_sha256=None)
    for directory in (a, b):
        (directory / "result.json").write_text(json.dumps({"step": 1144, "train_sha256": "abc"}))
    _, _, blocks = paired_blocks(a, b)
    np.testing.assert_array_equal(blocks, np.arange(1024))
    (b / "result.json").write_text(json.dumps({"step": 1144, "train_sha256": "other"}))
    with pytest.raises(ValueError, match="train_sha256"):
        paired_blocks(a, b)
