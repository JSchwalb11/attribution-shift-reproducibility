"""Small statistical regression tests for the clean-only analysis."""

import unittest
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from reproduce import make_accelerated_stats, reconstruct_pairs, weighted_stats


class ReproductionTests(unittest.TestCase):
    def test_pairs_exclude_unmeasured_cells_and_sum_endpoint_times(self):
        raw = np.array([[[2.0], [6.0]], [[7.0], [2.0]], [[8.0], [5.0]]])
        seconds = np.array([[[0.1], [0.2]], [[0.3], [0.4]], [[0.5], [0.6]]])
        status = np.array([[["measured"], ["unavailable"]],
                           [["measured"], ["measured"]],
                           [["measured"], ["measured"]]])
        delta, latency = reconstruct_pairs(raw, seconds, status, [(0, 1), (0, 2), (1, 2)])
        np.testing.assert_array_equal(delta, [[[5.0, np.nan]], [[6.0, np.nan]], [[1.0, 3.0]]])
        np.testing.assert_allclose(latency, [[[400.0, np.nan]], [[600.0, np.nan]], [[800.0, 1000.0]]])

    def test_weighted_ties_and_medians_match_explicit_resampling(self):
        x = np.array([[1.0, 1.0, 3.0, 7.0, 9.0]])
        y = np.array([[3.0, 2.0, 2.0, 8.0, 1.0]])
        t = np.array([[8.0, 2.0, 4.0, 1.0, 5.0]])
        mask = np.array([[True, True, True, True, False]])
        w = np.array([[2, 1, 1, 0, 1], [1, 0, 1, 2, 1], [0, 3, 0, 0, 2]])
        rho, med = weighted_stats(x, y, t, mask, w)
        for i, counts in enumerate(w[:2]):
            indices = np.repeat(np.arange(5), counts * mask[0])
            self.assertAlmostEqual(float(rho[0, i]), float(spearmanr(x[0, indices], y[0, indices]).statistic), places=6)
            self.assertAlmostEqual(float(med[0, i]), float(np.median(t[0, indices])), places=6)
        self.assertTrue(np.isnan(rho[0, 2]))
        self.assertEqual(med[0, 2], 2)

    def test_resample_with_no_eligible_photos_is_undefined(self):
        v = np.array([[1.0, 2.0]])
        rho, med = weighted_stats(v, v, v, np.array([[False, False]]), np.array([[1, 1]]))
        self.assertTrue(np.isnan(rho[0, 0]))
        self.assertTrue(np.isnan(med[0, 0]))

    def test_optional_acceleration_preserves_ties_missingness_and_weighted_median(self):
        x = np.array([[2.0, 1.0, 2.0, np.nan, 5.0], [1.0, 1.0, 1.0, 8.0, 8.0]])
        y = np.array([[3.0, 2.0, 2.0, np.nan, 1.0], [4.0, 1.0, 2.0, 9.0, 9.0]])
        t = np.array([[8.0, 2.0, 4.0, np.nan, 5.0], [2.0, 1.0, 3.0, 5.0, 3.0]])
        w = np.array([[2, 1, 1, 1, 0], [1, 0, 1, 2, 1], [0, 3, 0, 0, 2]])
        mask = np.isfinite(x)
        with tempfile.TemporaryDirectory() as temp:
            stats = make_accelerated_stats(Path(temp), 2)
            rho, med = stats(x, y, t, mask, w)
        for b in range(len(x)):
            for i, counts in enumerate(w):
                indices = np.repeat(np.arange(5), counts * mask[b])
                self.assertAlmostEqual(float(med[b, i]), float(np.median(t[b, indices])), places=6)
                if np.unique(x[b, indices]).size < 2 or np.unique(y[b, indices]).size < 2:
                    self.assertTrue(np.isnan(rho[b, i]))
                else:
                    self.assertAlmostEqual(float(rho[b, i]), float(spearmanr(x[b, indices], y[b, indices]).statistic), places=6)


if __name__ == "__main__":
    unittest.main()
