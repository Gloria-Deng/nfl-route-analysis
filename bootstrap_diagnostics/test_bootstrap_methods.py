import unittest
import numpy as np

from bootstrap_methods import fixed_residual_draws, full_refit_draws, weighted_fwl_draws
from synthetic_check import definitions, fixture


class BootstrapMethodTests(unittest.TestCase):
    def setUp(self):
        self.env, _ = definitions()
        self.frame = fixture()
        self.cell = self.env["Cell"](self.frame, np.arange(len(self.frame)), "outcome", "metric")
        self.weights = np.random.default_rng(12777).multinomial(16, np.full(16, 1 / 16), size=40)
        self.args = (self.cell.x, self.cell.y, self.cell.Xc, self.cell.gid, self.weights)

    def test_unweighted_fwl_equals_point_fit(self):
        args = (*self.args[:4], np.ones((1, 16)))
        expected = self.cell.fit()["beta"]
        self.assertAlmostEqual(fixed_residual_draws(*args)[0], expected, places=12)
        self.assertAlmostEqual(full_refit_draws(*args)[0], expected, places=12)

    def test_fixed_residual_bootstrap_is_not_full_refit(self):
        delta = np.max(np.abs(fixed_residual_draws(*self.args) - full_refit_draws(*self.args)))
        self.assertGreater(delta, 0.01)

    def test_per_draw_weighted_fwl_equals_full_refit(self):
        np.testing.assert_allclose(weighted_fwl_draws(*self.args), full_refit_draws(*self.args), atol=1e-12, rtol=0)

    def test_weighted_fit_equals_explicit_player_row_replication(self):
        x, y, ctx, ids, weights = self.args
        explicit = []
        for w in weights:
            rows = np.repeat(np.arange(len(x)), w[ids])
            explicit.append(np.linalg.lstsq(np.column_stack([x, ctx])[rows], y[rows], rcond=None)[0][0])
        np.testing.assert_allclose(full_refit_draws(*self.args), explicit, atol=1e-12, rtol=0)

    def test_replication_matches_actual_legacy_method(self):
        self.env["RNG"] = np.random.default_rng(12777)
        lo, hi, valid = self.cell.boot_ci(B=40)
        np.testing.assert_allclose([lo, hi], np.percentile(fixed_residual_draws(*self.args), [2.5, 97.5]), atol=1e-12, rtol=0)
        self.assertEqual(valid, 40)

    def test_rank_deficient_context_still_identifiable(self):
        x, y, ctx, ids, weights = self.args
        duplicate_context = np.column_stack([ctx, ctx[:, 1]])
        args = x, y, duplicate_context, ids, weights
        np.testing.assert_allclose(weighted_fwl_draws(*args), full_refit_draws(*args), atol=1e-12, rtol=0)
        np.testing.assert_allclose(full_refit_draws(*args), full_refit_draws(*self.args), atol=1e-12, rtol=0)

    def test_unidentified_resample_is_flagged_not_fabricated(self):
        weights = np.zeros((1, 16))
        weights[0, 0] = 16
        args = *self.args[:4], weights
        self.assertTrue(np.isnan(full_refit_draws(*args)[0]))
        self.assertTrue(np.isnan(weighted_fwl_draws(*args)[0]))

    def test_negative_weights_rejected(self):
        weights = self.weights.astype(float)
        weights[0, 0] = -1
        with self.assertRaises(ValueError):
            full_refit_draws(*self.args[:4], weights)

    def test_nonfinite_values_rejected(self):
        x = self.cell.x.copy()
        x[0] = np.nan
        with self.assertRaises(ValueError):
            full_refit_draws(x, *self.args[1:])

    def test_no_mutation(self):
        copies = [np.array(a, copy=True) for a in self.args]
        full_refit_draws(*self.args)
        for actual, original in zip(self.args, copies):
            np.testing.assert_array_equal(actual, original)


if __name__ == "__main__":
    unittest.main()
