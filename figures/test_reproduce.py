"""Tests that the reproduction uses the manuscript figure geometry."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import reproduce


class ManuscriptFigureTests(unittest.TestCase):
    def test_full_tracking_render_uses_manuscript_canvas(self):
        # The expected CSV is a small test fixture only. Production rendering
        # consumes the freshly recomputed file from the analysis runner.
        with tempfile.TemporaryDirectory() as scratch:
            results = Path(scratch) / "results"
            outputs = Path(scratch) / "figures"
            (results / "clean").mkdir(parents=True)
            (results / "supporting").mkdir()
            outputs.mkdir()
            shutil.copyfile(ROOT / "clean/expected-intervals.csv",
                            results / "clean/metric-summary-with-intervals.csv")
            (results / "supporting/supporting-checks.json").write_text(json.dumps({
                "focus": {"archived_examples": {"matched_finite_pairs": 191033}}
            }), encoding="utf-8")
            reproduce.tracking_figure(ROOT, results, outputs)
            with Image.open(outputs / "figure-2-numerical-reconstruction.png") as figure:
                self.assertEqual(figure.size, (3900, 4433))
                self.assertAlmostEqual(figure.info["dpi"][0], 600, delta=.01)
                self.assertAlmostEqual(figure.info["dpi"][1], 600, delta=.01)
            self.assertTrue((outputs / "figure-2-numerical-reconstruction.pdf").is_file())

    def test_points_only_does_not_emit_incomplete_manuscript_figure(self):
        with tempfile.TemporaryDirectory() as scratch:
            results = Path(scratch) / "results"
            outputs = Path(scratch) / "figures"
            (results / "clean").mkdir(parents=True)
            outputs.mkdir()
            shutil.copyfile(ROOT / "clean/expected-points.csv",
                            results / "clean/metric-summary-points.csv")
            self.assertFalse(reproduce.tracking_figure(ROOT, results, outputs))
            self.assertEqual(list(outputs.iterdir()), [])

    def test_shift_render_uses_manuscript_canvas(self):
        # Use the supplied figure aggregates as a small stand-in for the
        # numerical analysis output, not as a second plotting implementation.
        with (ROOT / "supporting/data/repeat-summary.csv").open(newline="") as f:
            means = list(csv.DictReader(f))
        with (ROOT / "supporting/data/repeat-quantiles.csv").open(newline="") as f:
            quantiles = {(r["condition"], r["key"]):
                         [float(r[k]) for k in ("p025", "q1", "median", "q3", "p975")]
                         for r in csv.DictReader(f)}
        methods = {r["method"]: {
            "clean_repeat_mean": float(r["baseline_mean"]),
            "clean_repeat_quantiles": quantiles["baseline", r["method"]],
            "archived_paired_mean": float(r["fgsm_mean"]),
            "archived_paired_quantiles": quantiles["fgsm", r["method"]],
        } for r in means}
        with tempfile.TemporaryDirectory() as scratch:
            results = Path(scratch) / "results"
            outputs = Path(scratch) / "figures"
            (results / "supporting").mkdir(parents=True)
            outputs.mkdir()
            (results / "supporting/supporting-checks.json").write_text(json.dumps({
                "repeat": {"methods": methods, "clean_repeat_pairs_per_method": 301350,
                           "paired_pairs_per_method": 14700}
            }), encoding="utf-8")
            reproduce.repeat_figure(ROOT, results, outputs)
            with Image.open(outputs / "figure-3-numerical-reconstruction.png") as figure:
                self.assertEqual(figure.size, (4272, 2676))
                self.assertAlmostEqual(figure.info["dpi"][0], 600, delta=.01)
                self.assertAlmostEqual(figure.info["dpi"][1], 600, delta=.01)
            self.assertTrue((outputs / "figure-3-numerical-reconstruction.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
