"""Check the final grid settings, shared run locks and validation reports on CPU."""
import fcntl
import hashlib
import json
from types import SimpleNamespace

import pytest

from experiments.prefix_lm import grid, train


def test_grid_recipes_and_preview(tmp_path, capsys):
    assert sorted(grid.MICROBATCHES) == list(range(64, 769, 64))
    assert grid.DEPTHS == [3, 6, 9, 12]
    assert grid.SEED == 45 and grid.STEPS * train.INPUTS == 20_000_014_336
    for width, batches in grid.MICROBATCHES.items():
        for depth, micro in batches.items():
            assert train.WINDOWS_PER_UPDATE % micro == 0
            lr = 0.009237604 if depth == 9 else 0.011313708
            assert grid.PEAK[depth] == pytest.approx(lr)
            train.main(["--root", str(tmp_path), "--width", str(width), "--depth", str(depth)])
            text = capsys.readouterr().out
            assert f"w{width}_d{depth}" in text and f"microbatch={micro}" in text and "steps=76294" in text
    assert not list(tmp_path.iterdir())


def test_grid_deadline_preserves_horizon(monkeypatch):
    args = SimpleNamespace(pause_at=1000, pause_after=None, steps=grid.STEPS)
    monkeypatch.setattr(train.time, "time", lambda: 999.9)
    assert not train.should_pause(args, 8582)
    monkeypatch.setattr(train.time, "time", lambda: 1000)
    assert train.should_pause(args, 8583)
    assert not train.should_pause(args, grid.STEPS)
    args.pause_at, args.pause_after = None, 12345
    assert not train.should_pause(args, 8583)
    assert train.should_pause(args, 12345)


def test_cooldown_from_another_mount_requires_pinned_fingerprints(tmp_path):
    parent = dict(individual=True, steps=76294, data="/remote/corpus", seed=45,
                  manifest_sha256=hashlib.sha256(grid.E0_MANIFEST.read_bytes()).hexdigest(),
                  val_sha256=grid.E0_VALIDATION)
    (tmp_path / "trial.json").write_text(json.dumps(parent))
    child = dict(parent, steps=19073, data="/local/corpus")
    assert train.fork_checkpoint(tmp_path, child, cooldown=True) == (tmp_path / "step-17166.pt", 17166)
    for key in ("manifest_sha256", "val_sha256"):
        (tmp_path / "trial.json").write_text(json.dumps({**parent, key: "different"}))
        with pytest.raises(ValueError, match="settings"):
            train.fork_checkpoint(tmp_path, child, cooldown=True)
        with pytest.raises(ValueError, match="settings"):
            train.fork_checkpoint(tmp_path, {**child, key: "different"}, cooldown=True)


def test_locked_runs_and_separate_budgets(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(train, "train", lambda args: calls.append(args))
    monkeypatch.setattr(grid, "ROOT", tmp_path / "grid48")
    flags = ["--width", "448", "--depth", "6", "--run"]
    train.main(flags)
    lock_path = grid.ROOT / ".locks/w448_d6/.pool.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit):
            train.main(flags)
    train.main([*flags, "--steps", "9537", "--cooldown-from", str(calls[0].output)])
    full, short = calls
    assert short.output != full.output == short.cooldown_from
    assert full.steps == 76294 and short.steps == 9537


def test_report_only_counts_matching_endpoints(tmp_path):
    width, depth = 128, 3
    path = tmp_path / "w128_d3"
    path.mkdir()
    assert list(grid.table(tmp_path))[3].count("—") == 4
    lr = grid.PEAK[depth]
    meta = dict(width=2, depth=depth, seed=45, steps=76294, e0=True, individual=True, lr=lr, row_init_std=0.04,
                residual="add", scale=1.0, output_init_scale=1.0, embedding_std=0.02, mu_elastic_hidden=True,
                position_embedding_type="rope", rope_theta=10000.0, cuda_graph=True, attention_backend="flash_attn",
                bf16_reduced_precision_reduction=False, deterministic=True, validation_targets=33521664,
                validation_subset="full", input_tokens=20_000_014_336, microbatch_size=128,
                input_layout=[16, 4, 4, 1024], train_hash_scheme="sha256-chain-per-update",
                gradient_accumulation_steps=2, max_norm=1.0, adam_groups=[[lr, 0.01], [lr/2, 0.02]],
                optimizer=dict(name="AdamW", lr=lr, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8),
                schedule=dict(warmup_steps=500, decay_ratio=0.1, decay_type="linear", lr_min=0.0),
                manifest_sha256=hashlib.sha256(grid.E0_MANIFEST.read_bytes()).hexdigest(), val_sha256=grid.E0_VALIDATION)
    (path / "trial.json").write_text(json.dumps(meta))
    result = dict(validation_ce=4.123456, step=76294, train_sha256=grid.TRAIN_HASH[76294])
    (path / "result.json").write_text(json.dumps(result))
    assert list(grid.table(tmp_path))[3] == "| 128 | 4.12346 | — | — | — |"
    (path / "result.json").write_text(json.dumps(dict(result, train_sha256="other")))
    with pytest.raises(ValueError, match="sampling order"):
        grid.score(path, width, depth)
    (path / "trial.json").write_text(json.dumps(dict(meta, depth=6)))
    with pytest.raises(ValueError, match="depth"):
        grid.score(path, width, depth)
