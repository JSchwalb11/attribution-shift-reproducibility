import unittest

import numpy as np

class FrontierTests(unittest.TestCase):
    def setUp(self):
        try:
            from sensitivity import reproduce
        except ImportError as exc:
            self.fail(f"Sensitivity analysis entrypoint is unavailable: {exc}")
        self.pareto_membership = reproduce.pareto_membership
        self.accepted_draws = reproduce.accepted_draws

    def test_pareto_dominance_is_strict_in_at_least_one_coordinate(self):
        # Equal points are both retained; a slower or lower-rho point is not.
        rho = np.array([0.4, 0.4, 0.4, 0.3, 0.6])
        cost = np.array([1.0, 1.0, 2.0, 0.5, 4.0])
        np.testing.assert_array_equal(
            self.pareto_membership(rho, cost), [True, True, False, True, True])

    def test_frontier_varies_by_draw_and_excludes_nonfinite_points(self):
        # The first metric dominates draw 1; the second dominates draw 2.
        rho = np.array([[0.4, 0.3], [0.2, 0.5], [np.nan, 0.6]])
        cost = np.array([[1.0, 2.0], [2.0, 1.0], [0.5, np.inf]])
        np.testing.assert_array_equal(self.pareto_membership(rho, cost),
                                      [[True, False], [False, True], [False, False]])

    def test_acceptance_requires_shared_95_percent_retention_and_finite_metrics(self):
        rho = np.array([[0.2, 0.3, 0.4, 0.5], [0.1, 0.2, np.nan, 0.4]])
        cost = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, np.inf]])
        np.testing.assert_array_equal(
            self.accepted_draws(np.array([0.95, 0.949, 1.0, 1.0]), rho, cost),
            [True, False, False, False])


if __name__ == "__main__":
    unittest.main()
