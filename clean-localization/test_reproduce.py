"""Regression tests for reference coverage and score-version provenance."""

import unittest

import numpy as np
import pandas as pd

import reproduce


class CoverageTests(unittest.TestCase):
    def setUp(self):
        # Two checkpoints, two draws, two classes with two photos apiece.
        # Repeated method, metric and draw cells must not inflate coverage.
        self.manifest = pd.DataFrame({"draw": [1, 1, 2, 2],
                                      "model": ["a", "b", "a", "b"]})
        self.photos = pd.DataFrame({"class_name": ["x", "x", "y", "y"]})
        mask = np.array([[1, 0, 1, 1], [0, 1, 0, 1],
                         [1, 0, 1, 1], [0, 1, 0, 1]], dtype=bool)
        self.measured = np.broadcast_to(mask[:, None, :, None], (4, 2, 4, 3)).copy()

    def test_coverage_counts_unique_photo_checkpoint_units(self):
        self.assertTrue(callable(getattr(reproduce, "reference_coverage", None)))
        classes, checkpoints, pooled = reproduce.reference_coverage(
            self.manifest, self.photos, self.measured)
        self.assertEqual(classes["available_references"].tolist(), [2, 3])
        self.assertEqual(classes["scheduled_references"].tolist(), [4, 4])
        self.assertEqual(checkpoints["available_references"].tolist(), [3, 2])
        self.assertEqual(checkpoints["scheduled_references"].tolist(), [4, 4])
        self.assertEqual(pooled, {
            "available_references": 5, "scheduled_references": 8,
            "unavailable_references": 3, "coverage_fraction": 0.625})

    def test_coverage_rejects_draw_or_metric_specific_inconsistency(self):
        self.assertTrue(callable(getattr(reproduce, "reference_coverage", None)))
        unequal_draw = self.measured.copy()
        unequal_draw[2, :, 0, :] = False
        with self.assertRaises(ValueError):
            reproduce.reference_coverage(self.manifest, self.photos, unequal_draw)
        unequal_metric = self.measured.copy()
        unequal_metric[0, 0, 0, 0] = False
        with self.assertRaises(ValueError):
            reproduce.reference_coverage(self.manifest, self.photos, unequal_metric)


class ProjectionTests(unittest.TestCase):
    def test_counts_recovery_without_changing_prior_values(self):
        self.assertTrue(callable(getattr(reproduce, "projection_retention", None)))
        old = np.array([0.5, np.nan, 1.0, np.nan])
        updated = np.array([np.nextafter(0.5, 1.0), 0.3, 1.0, np.nan])
        result = reproduce.projection_retention(old, np.isfinite(old),
                                                 updated, np.isfinite(updated))
        self.assertEqual(result["retained_measured_rows"], 2)
        self.assertEqual(result["newly_recovered_rows"], 1)
        self.assertAlmostEqual(result["max_abs_score_difference"],
                               1.1102230246251565e-16, places=20)

    def test_rejects_lost_or_changed_previously_measured_values(self):
        self.assertTrue(callable(getattr(reproduce, "projection_retention", None)))
        old = np.array([0.5, np.nan])
        for updated in (np.array([np.nan, 0.4]), np.array([0.6, 0.4])):
            with self.subTest(updated=updated):
                with self.assertRaises(ValueError):
                    reproduce.projection_retention(old, np.isfinite(old),
                                                     updated, np.isfinite(updated))


if __name__ == "__main__":
    unittest.main()
