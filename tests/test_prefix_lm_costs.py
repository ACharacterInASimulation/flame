"""Check useful E0 costs independently of the training stack."""

import unittest

from benchmarks.prefix_lm import costs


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
                row = costs.cost(k, d)
                self.assertEqual(row["total_flops"], base)
                self.assertEqual(row["decode_flops"], base + 2 * 1024 * d * h)
                self.assertEqual(row["parameters"], d * weights + (13 * d + 2) * h + 50257 * h)
                self.assertGreaterEqual(row["dense_masked_flops"], base)

    def test_generated_tables(self):
        tables = costs.build()
        self.assertEqual(len(tables["forward.tsv"].splitlines()), 49)
        self.assertEqual(len(tables["matches.tsv"].splitlines()), 73)

    def test_interpolation_support(self):
        grid = {(k, d): costs.cost(k, d) for k in costs.WIDTHS for d in costs.DEPTHS}
        bounds = {"body_flops": {3: 5, 6: 8, 9: 10}, "total_flops": {3: 7, 6: 9, 9: 10}}
        matches = list(costs.brackets(grid))
        self.assertEqual(len(matches), 72)
        for row in matches:
            if row["reference_k"] > bounds[row["metric"]][row["depth"]]:
                self.assertIsNone(row["lower_k"])
                self.assertIsNone(row["upper_k"])
            else:
                self.assertLessEqual(row["lower_flops"], row["target_flops"])
                self.assertLessEqual(row["target_flops"], row["upper_flops"])
                self.assertIn(row["upper_k"] - row["lower_k"], (0, 1))
