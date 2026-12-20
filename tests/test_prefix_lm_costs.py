"""Reference checks for the design tables, independent of the training stack."""

import unittest

from experiments.prefix_lm import costs


class TestPrefixLMCosts(unittest.TestCase):
    def test_draft_table_12(self):
        expected_body_millions = [2.8, 6.7, 11.8, 18.1, 25.6, 34.2, 44.0, 55.1, 67.2, 80.6, 95.2, 110.9]
        for k, expected in enumerate(expected_body_millions, 1):
            row = costs.cost(k, 12, "add")
            self.assertEqual(round(row["body_flops"] / 1e6, 1), expected)
            self.assertEqual(row["head_flops"], 2 * k * 64 * 50257)
            self.assertEqual(row["kv_bytes_per_token"], 3072 * k)

    def test_grid_by_block_rows(self):
        for k in range(1, 13):
            h = k * 64
            weights = sum(4 * 64 * (64 * r) + 256 * (64 * r) + 64 * (256 * r) for r in range(1, k + 1))
            for d in (3, 6, 9, 12):
                base = 2 * d * (weights + 1024 * h) + 2 * h * 50257
                groups = d // 3
                visits = {"add": 0, "full": d * (2 * d + 3), "block6": 6 * groups * (groups + 3) // 2}
                for mode, n in visits.items():
                    row = costs.cost(k, d, mode)
                    self.assertEqual(row["source_visits"], n)
                    self.assertEqual(row["total_flops"], base + 4 * h * n)
                    self.assertEqual(row["decode_flops"], base + 4 * h * n + 2 * 1024 * d * h)
                    self.assertEqual(row["query_params"], 2 * d * h if n else 0)
                    self.assertGreaterEqual(row["dense_masked_flops"], row["total_flops"])

    def test_scalar_cost_and_partial_group(self):
        self.assertEqual(costs.cost(12, 12, "full")["attnres_net_ops"], 1512504)
        self.assertEqual(costs.cost(12, 12, "block6")["attnres_net_ops"], 393624)
        self.assertEqual(costs.cost(1, 4, "block6")["source_visits"], 6 * 2 + 2 * 3)

    def test_shared_readouts(self):
        rows = {(r["arm"], r["residual"]): r for r in costs.shared_passes()}
        self.assertEqual(len(rows), 9)
        for variant, n in (("add", 0), ("full", 363), ("block6", 93)):
            joint = rows["joint", variant]
            self.assertEqual(joint["losses"], 48)
            self.assertEqual(joint["source_visits"], n)
            self.assertEqual(joint["head_flops"], 4 * rows["width", variant]["head_flops"])
            self.assertEqual(joint["forward_flops"], rows["depth", variant]["forward_flops"])

    def test_interpolation_support(self):
        grid = {(v, k, d): costs.cost(k, d, v) for v in costs.RESIDUALS for k in costs.WIDTHS for d in costs.DEPTHS}
        bounds = {"body_flops": {3: 5, 6: 8, 9: 10}, "total_flops": {3: 7, 6: 9, 9: 10}}
        matches = list(costs.brackets(grid))
        self.assertEqual(len(matches), 216)
        for row in matches:
            if row["reference_k"] > bounds[row["metric"]][row["depth"]]:
                self.assertIsNone(row["lower_k"])
                self.assertIsNone(row["upper_k"])
            else:
                self.assertLessEqual(row["lower_flops"], row["target_flops"])
                self.assertLessEqual(row["target_flops"], row["upper_flops"])
                self.assertIn(row["upper_k"] - row["lower_k"], (0, 1))
