"""Exercise the independent queue without Slurm or GPUs."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.prefix_lm import plan_individual as plan
from experiments.prefix_lm import run_individual as grid


class TestGridRunner(unittest.TestCase):
    def setUp(self):
        self.rows = list(plan.grid(plan.GRID_MODE, plan.GRID_LR))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_tasks(self):
        tasks = list(grid.tasks(self.rows))
        self.assertEqual(len(tasks), 96)
        self.assertEqual(len({(r["run_id"], name) for r, name, _ in tasks}), 96)
        self.assertEqual([b["steps"] for _, _, b in tasks], [9537] * 48 + [19073] * 48)
        self.assertEqual([r for r, _, _ in tasks[:11]], self.rows[:11])
        self.assertEqual(tasks[48][0]["params"], 85511424)

    def test_fork_and_recovery(self):
        row = self.rows[3]
        args = (self.root, self.root / row["run_id"], row, "5B", plan.costs.STUDY["budgets"][1])
        cmd = grid.command(*args)
        self.assertIn("--individual", cmd)
        self.assertNotIn("--all-widths", cmd)
        self.assertEqual(cmd[-2:], ["--extend-from", str(args[1] / "2.5B")])
        (args[1] / "5B").mkdir(parents=True)
        (args[1] / "5B/resume.pt").touch()
        cmd = grid.command(*args)
        self.assertIn("--resume", cmd)
        self.assertNotIn("--extend-from", cmd)

    @patch.dict(os.environ, SLURM_JOB_ID="1", SLURM_STEP_ID="0", SLURM_PROCID="1", CUDA_VISIBLE_DEVICES="0")
    @patch.object(grid, "verify")
    @patch.object(grid.subprocess, "run")
    def test_claims_and_rollover(self, run, verify):
        args = SimpleNamespace(root=self.root, data=self.root, wave="first", stop_claiming=float("inf"))
        refs = {"2.5B": {}, "5B": {}}
        rows = self.rows[:2]
        (self.root / rows[0]["run_id"]).symlink_to(self.root / "reused", target_is_directory=True)
        out = self.root / rows[1]["run_id"] / "2.5B"
        grid.worker(args, rows, refs)
        grid.worker(args, rows, refs)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][-1], "9537")
        out.mkdir()
        (out / "resume.pt").touch()
        args.wave = "next"
        grid.worker(args, rows, refs)
        self.assertEqual(run.call_count, 2)
        self.assertIn("--resume", run.call_args.args[0])
        (out / "result.json").touch()
        grid.worker(args, rows, refs)
        self.assertEqual(run.call_count, 3)
        self.assertIn("--extend-from", run.call_args.args[0])
        self.assertTrue(verify.called)
