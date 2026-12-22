"""Cross-check the individual training plan without importing the GPU stack."""

import unittest
from itertools import product

from experiments.prefix_lm import costs
from experiments.prefix_lm import plan_individual as plan


class TestIndividualPlan(unittest.TestCase):
    def test_grid_and_controls(self):
        for mode, lr in product(plan.MODES, plan.RATES):
            with self.subTest(mode=mode, lr=lr):
                grid = list(plan.grid(mode, lr))
                probes = list(plan.calibration(lr))
                self.assertEqual(len(grid), 48)
                self.assertEqual(
                    {(r["width"], r["depth"]) for r in grid},
                    set(product(range(1, 13), (3, 6, 9, 12))),
                )
                self.assertEqual(
                    {(r["seed"], r["peak_lr"], r["steps"]) for r in grid},
                    {(42, lr, 9537)},
                )
                self.assertEqual(
                    {r["residual"] for r in grid if r["depth"] == 3}, {"add"}
                )
                self.assertEqual(
                    {r["residual"] for r in grid if r["depth"] > 3}, {mode}
                )
                self.assertEqual(len(probes), 14)
                self.assertEqual(len({r["run_id"] for r in probes}), 14)
                self.assertEqual([r for r in grid if r in probes], grid[:4])
                self.assertEqual(len({r["run_id"] for r in grid + probes[:10]}), 54)
                self.assertEqual(len({r["run_id"] for r in grid + probes}), 58)

    def test_anchor_coverage(self):
        early = {
            (r["width"], r["depth"])
            for r in plan.grid("add", 0.0037)
            if r["stage"] != "finish"
        }
        grid = {
            (v, k, d): costs.cost(k, d, v)
            for v in costs.RESIDUALS
            for k in costs.WIDTHS
            for d in costs.DEPTHS
        }
        for row in costs.brackets(grid):
            if (row["residual"], row["metric"]) == ("add", "total_flops") and row[
                "reference_k"
            ] in (1, 3, 4):
                self.assertIn((row["reference_k"], 12), early)
                for side in ("lower_k", "upper_k"):
                    self.assertIn((row[side], row["depth"]), early)

    def test_checked_in_table(self):
        self.assertEqual((plan.GRID_MODE, plan.GRID_LR), ("completep", 0.0037))
        rows = list(plan.grid(plan.GRID_MODE, plan.GRID_LR))
        self.assertEqual(costs.tsv(rows), plan.TABLE.read_text())
        self.assertEqual(plan.INPUTS, 2_500_067_328)
        self.assertEqual(min(r["params"] for r in rows), 3_432_064)
        self.assertEqual(max(r["params"] for r in rows), 85_511_424)
        self.assertEqual(
            sum(r["approx_train_flops"] for r in rows), 25_405_072_010_649_796_608
        )
