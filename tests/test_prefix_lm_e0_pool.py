"""Exercise the width-64 GPU pool without training or scheduling GPU jobs."""
import argparse
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import torch

from experiments.prefix_lm.width_tuning import pool
from experiments.prefix_lm.width_tuning import sweep as plan


def test_pool_preview_preserves_mask_and_outputs(tmp_path):
    script = Path(plan.__file__).parent / "run_w64_pool.sh"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="6,2,4")
    out = subprocess.check_output([script, "--root", tmp_path, "--stage", "A"], env=env, cwd=tmp_path, text=True)
    assert "3 GPU workers ['6', '2', '4']" in out
    assert out.count("start w64_d6/A") == 21
    assert not list(tmp_path.iterdir())


def test_device_cap_and_invalid_allocations(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert pool.devices(None, True) == ["0", "1", "2"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb,GPU-ccc")
    assert pool.devices(2, True) == ["GPU-aaa", "GPU-bbb"]
    assert len(pool.devices(4, True)) == 3
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,1,0")
    with pytest.raises(ValueError, match="duplicate"):
        pool.devices(None, True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,2")
    with pytest.raises(ValueError, match="CUDA sees"):
        pool.devices(None, True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="No GPUs"):
        pool.devices(None, True)


def test_pool_lock_and_array_workers(tmp_path):
    with plan.run_lock(tmp_path), plan.run_lock(tmp_path):
        with pytest.raises(ValueError, match="Another launcher"):
            with plan.run_lock(tmp_path, pool=True):
                pytest.fail("A pool started over array workers")
    with plan.run_lock(tmp_path, pool=True):
        for exclusive in (True, False):
            with pytest.raises(ValueError, match="Another launcher"):
                with plan.run_lock(tmp_path, pool=exclusive):
                    pytest.fail("Two launchers share the same pool")


def test_queue_refills_recovers_and_transfers_across_depths(tmp_path, monkeypatch):
    args = argparse.Namespace(root=tmp_path / "out", data=tmp_path, depths=[6, 3, 9, 12],
                              stage="all", gpus=None, run=True, reference_root=None)
    (tmp_path / "dataset_manifest.json").write_text("{}")
    live = set()
    started = []

    class Worker:
        returncode = None

        def __init__(self, cmd, *, env, **kwargs):
            self.args = cmd
            self.gpu = env["CUDA_VISIBLE_DEVICES"]
            assert self.gpu not in live
            live.add(self.gpu)
            self.path = Path(cmd[cmd.index("--output") + 1])
            self.key = str(self.path.relative_to(args.root))
            self.path.mkdir(exist_ok="--resume" in cmd)
            self.pid = len(started) + 1
            self.delay = 4 if self.key == "w64_d6/A01" else 0
            started.append((self.key, self.gpu, cmd))

        def poll(self):
            if self.delay:
                self.delay -= 1
                return None
            live.remove(self.gpu)
            if self.key == "w64_d6/A05" and "--resume" not in self.args:
                (self.path / "resume.pt").touch()
                self.returncode = 9
            else:
                (self.path / "result.json").write_text("{}")
                self.returncode = 0
            return self.returncode

    def synthetic_score(path, t, depth, data, fingerprints):
        assert (path / "result.json").is_file()
        return abs(t.lr - 0.002) + abs(t.wd - 0.1) + abs(t.std - 0.04)

    monkeypatch.setattr(pool.subprocess, "Popen", Worker)
    monkeypatch.setattr(plan, "score", synthetic_score)
    monkeypatch.setattr(pool.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7,1")
    with pytest.raises(ValueError, match="A05"):
        pool.launch(args)
    assert len(started) == 21 and not live
    assert [gpu for _, gpu, _ in started[:4]] == ["5", "7", "1", "7"]
    assert all(key.startswith("w64_d6/A") for key, _, _ in started)
    events = [json.loads(line) for line in (args.root / "pool.jsonl").read_text().splitlines()]
    assert [e["trial"] for e in events if e["status"] == "failed"] == ["w64_d6/A05"]

    # A new allocation has only two GPUs. The previous 20 valid results survive.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    pool.launch(args)
    assert started[21][0] == "w64_d6/A05" and "--resume" in started[21][2]
    assert all(gpu in ("2", "3") for _, gpu, _ in started[21:])
    assert [key for key, _, _ in started[22:36]] == [f"w64_d6/B{i:02}" for i in range(1, 13)] + [
        "w64_d6/C01", "w64_d6/C02"]
    counts = Counter(key for key, _, _ in started)
    assert counts.pop("w64_d6/A05") == 2 and set(counts.values()) == {1}
    for depth in [3, 9, 12]:
        cmd = next(cmd for key, _, cmd in started if key == f"w64_d{depth}/A11")
        assert float(cmd[cmd.index("--lr") + 1]) == 0.002 * math.sqrt(6 / depth)
        assert float(cmd[cmd.index("--row-init-std") + 1]) == 0.04
        assert (args.root / f"w64_d{depth}" / "best.json").is_file()
    completed = len(started)
    pool.launch(args)
    assert len(started) == completed and not live
