import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent


class TimingReproductionTest(unittest.TestCase):
    def module(self):
        self.assertTrue((HERE / "reproduce.py").is_file(), "timing reproducer is missing")
        spec = importlib.util.spec_from_file_location("timing_reproduction", HERE / "reproduce.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def inputs(self):
        means = np.asarray([
            [[1, 3], [2, 10], [8, 4]],
            [[4, 6], [5, 1], [1, 2]],
            [[5, 9], [8, 1], [1, 7]],
        ], dtype=float)
        # Point uses both draws; bootstrap replicates use the first or second twice.
        return means, np.asarray([[1, 1], [2, 0], [0, 2]])

    def test_weighted_draw_aggregation_and_paired_intervals(self):
        means, counts = self.inputs()
        rows = {r["comparison"]: r for r in self.module().summarize(means, counts)}
        self.assertEqual(len(rows), 5)
        expected = {
            "direct_tv": (2, 2.05, 3.95),
            "thresholded_support": (5, 2.075, 4.925),
            "entropy": (7, 7.025, 7.975),
            "thresholded_support_minus_direct_tv": (3, -1.875, 2.875),
            "entropy_minus_direct_tv": (5, 3.075, 5.925),
        }
        for key, want in expected.items():
            np.testing.assert_allclose(
                [rows[key][x] for x in ("mean_pair_ms", "low_ms", "high_ms")], want,
                rtol=0, atol=1e-12,
            )

    def test_rejects_invalid_resample_multiplicities(self):
        means, counts = self.inputs()
        counts[1] = [1, 0]  # a draw bootstrap must retain the original cohort size
        with self.assertRaises(ValueError):
            self.module().summarize(means, counts)

    def test_release_cli_matches_published_points_and_intervals(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "new-results"
            run = subprocess.run(
                [sys.executable, str(HERE / "reproduce.py"), "--output", str(out)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            with (out / "timing-summary.csv").open(newline="") as file:
                rows = {r["comparison"]: r for r in csv.DictReader(file)}
            self.assertEqual(len(rows), 5)
            self.assertAlmostEqual(float(rows["direct_tv"]["mean_pair_ms"]), 0.0703508807856343, places=12)
            self.assertAlmostEqual(float(rows["thresholded_support_minus_direct_tv"]["low_ms"]), -0.006913258820358, places=12)
            self.assertAlmostEqual(float(rows["entropy_minus_direct_tv"]["high_ms"]), 0.1547577224621421, places=12)


if __name__ == "__main__":
    unittest.main()
