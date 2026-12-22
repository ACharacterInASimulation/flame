"""Exercise stage transitions with synthetic results only."""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.prefix_lm.width_tuning import pool
from experiments.prefix_lm.width_tuning import sweep as plan


def test_one_seed_grid_and_stable_neighbors():
    a = plan.stage_a(6)
    assert len(set(a)) == 21
    assert sorted({t.lr for t in a}) == [0.001 * 2**j for j in range(-3, 4)]
    assert {t.std for t in a} == {0.02} and {t.wd for t in a} == set(plan.DECAYS)
    best = plan.Trial(0.002, 0.1, 0.02)
    scores = {t: 3.0 if t == best else 4.0 for t in a}
    b = plan.stage_b(scores)
    assert len(set(b)) == 12 and not set(b).intersection(a)
    assert {t.lr for t in b} == {0.001, 0.002, 0.004}
    assert {t.std for t in b} == {0.02 * 2**(k / 2) for k in (-2, -1, 1, 2)}
    assert all(t.wd == best.wd for t in b)
    assert not plan.stage_c({**scores, **dict.fromkeys(b, 5.0)}, 0.02)
    c = plan.stage_c({**scores, b[0]: 2.0}, 0.02)
    assert len(set(a + b + c)) == 35 and {t.wd for t in c} == set(plan.DECAYS[:2])
    assert all(t.lr == b[0].lr and t.std == b[0].std for t in c)
    del scores[plan.Trial(0.004, 0.1, 0.02)]
    assert {t.lr for t in plan.stage_b(scores)} == {0.0005, 0.001, 0.002}
    assert len(plan.stage_b({best: 4.0})) == 4
    with pytest.raises(ValueError, match="depth-6"):
        plan.stage_a(3)


@pytest.mark.parametrize("depth", [3, 6, 9, 12])
def test_shell_dry_runs_are_read_only(tmp_path, depth):
    script = Path(plan.__file__).parent / f"run_w64_d{depth}.sh"
    proc = subprocess.run([script, "--root", tmp_path], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert not list(tmp_path.iterdir())
    if depth == 6:
        assert proc.stdout.count("  lr=") == 21
    else:
        assert f"Depth {depth} waits for depth 6" in proc.stdout


@pytest.fixture
def simulated_training(monkeypatch):
    calls = []

    def fake_training(cmd, **kwargs):
        def arg(flag):
            return cmd[cmd.index("--" + flag) + 1]

        calls.append(cmd)
        assert {"--e0", "--cuda-graph", "--individual"}.issubset(cmd)
        assert arg("residual") == "add" and arg("attention-backend") == "flash_attn"
        assert arg("seed") == "45" and arg("width") == "1" and arg("steps") == "9537"
        path = Path(arg("output"))
        path.mkdir(exist_ok="--resume" in cmd)
        lr, wd, std = map(float, (arg("lr"), arg("weight-decay"), arg("row-init-std")))
        meta = dict(width=1, depth=int(arg("depth")), seed=45, e0=True, individual=True, steps=9537,
                    lr=lr, row_init_std=std, data=arg("data"), residual="add", scale=1.0, init_reference_depth=6,
                    embedding_std=0.02, mu_elastic_hidden=True, position_embedding_type="rope",
                    rope_theta=10000.0, cuda_graph=True,
                    bf16_reduced_precision_reduction=False, deterministic=True, validation_targets=33521664,
                    attention_backend="flash_attn", validation_subset="full", input_tokens=9537 * 262144,
                    optimizer=dict(weight_decay=wd, beta1=0.9, beta2=0.95, eps=1e-8),
                    manifest_sha256=hashlib.sha256(plan.E0_MANIFEST.read_bytes()).hexdigest(),
                    val_sha256=plan.E0_VALIDATION, schedule={}, max_norm=1.0, flash_attn_version="2.8",
                    torch=torch.__version__, init_sha256=str(std))
        (path / "trial.json").write_text(json.dumps(meta))
        loss = 4.0 + abs(lr - 0.002) + abs(wd - 0.1) + abs(std - 0.04)
        result = dict(validation_ce=loss, step=9537, train_sha256=plan.E0_TRAIN)
        (path / "result.json").write_text(json.dumps(result))

    monkeypatch.setattr(plan.subprocess, "run", fake_training)
    return calls


def test_run_resume_transfer_and_fingerprint_guard(tmp_path, simulated_training):
    calls = simulated_training
    args = SimpleNamespace(root=tmp_path, data=tmp_path, depth=6, index=None, run=True, stage="all")
    directory = tmp_path / "w64_d6"
    (directory / "A01").mkdir(parents=True)
    (directory / "A01" / "resume.pt").touch()
    best = plan.sweep(args, 6, {})
    assert "--resume" in calls[0] and len(calls) == 35
    assert best == plan.Trial(0.002, 0.1, 0.04)
    assert (directory / "best.json").is_file()
    for d in (3, 9, 12):
        args.depth = d
        reference = plan.sweep(args, 6, {})
        assert len(calls) == 35 and reference == best
        assert plan.stage_a(d, reference)[10].lr == best.lr * math.sqrt(6 / d)
        assert plan.stage_a(d, reference)[10].std == best.std
    result = directory / "A02" / "result.json"
    result.write_text(json.dumps(dict(json.loads(result.read_text()), train_sha256="different")))
    with pytest.raises(ValueError, match="token order"):
        plan.sweep(args, 6, {})
    (directory / "A02" / "exclude.txt").write_text("unstable")
    assert plan.sweep(args, 6, {}) == best
    result.unlink()
    (directory / "A02" / "exclude.txt").unlink()
    with pytest.raises(ValueError, match="Complete depth 6"):
        plan.sweep(args, 6, {})
    assert len(calls) == 35


def test_external_reference_is_read_only_and_checks_data_before_dispatch(tmp_path, monkeypatch, simulated_training):
    source = tmp_path / "original"
    plan.sweep(SimpleNamespace(root=source, data=Path("/original/data"), depth=6, index=None, run=True, stage="all"), 6, {})
    args = SimpleNamespace(root=tmp_path / "new", reference_root=source, data=tmp_path, depths=[3],
                           stage="A", gpus=3, run=True)
    (tmp_path / "dataset_manifest.json").write_bytes(plan.E0_MANIFEST.read_bytes())
    monkeypatch.setattr(pool, "devices", lambda *_: ["0", "1", "2"])
    monkeypatch.setitem(sys.modules, "flash_attn", SimpleNamespace(__version__="2.8"))
    events = []
    monkeypatch.setattr(plan, "check_data", lambda data: events.append(data))
    monkeypatch.setattr(pool, "dispatch", lambda *a: events.append(a[-1]))
    before = {p: p.stat().st_mtime_ns for p in source.rglob("*")}
    pool.launch(args)
    assert events == [tmp_path, plan.Trial(0.002, 0.1, 0.04)]
    assert before == {p: p.stat().st_mtime_ns for p in source.rglob("*")}
    assert len(simulated_training) == 35
    events.clear()
    result = source / "w64_d6/A02/result.json"
    result.write_text(json.dumps(dict(json.loads(result.read_text()), train_sha256="different")))
    with pytest.raises(ValueError, match="sampling order"):
        pool.launch(args)
    result.unlink()
    with pytest.raises(ValueError, match="Complete depth 6"):
        pool.launch(args)
    args.root = source
    with pytest.raises(ValueError, match="separate output"):
        pool.launch(args)
    assert not events
