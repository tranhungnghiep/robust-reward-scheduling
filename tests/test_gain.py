"""Exact identities, limits and extremal instances for the advantage test."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gain import dual_gain, primal, crossing, certify, local_coefficient


class GainTests(unittest.TestCase):
    def test_empty_or_singleton(self):
        for path in ([], [0.4]):
            self.assertEqual(dual_gain(path, 1, 2), 0.0)

    def test_zero_feedback(self):
        self.assertEqual(dual_gain([0.7, 0.5, 0.5], 1, 0), 0.0)

    def test_two_period_closed_form(self):
        value = dual_gain([0.5, 0.5], 1, 1)
        self.assertAlmostEqual(value, 0.5 * (5 - 2 * np.sqrt(6)) ** 2, places=13)
        self.assertEqual(dual_gain([0.5, 0.5], 1, 1, 0.25), 0.0)
        self.assertGreater(dual_gain([0.5, 0.5], 1, 1, 0.24), 0.0)

    def test_monotone_penalty_and_primal(self):
        r = np.array([0.97, 0.9, 0.82, 0.79])
        vals = [dual_gain(r, 0.75, 0.75, p) for p in (0.0, 0.1, 0.25, 1.0)]
        self.assertTrue(np.all(np.diff(vals) <= 0))
        for p, v in zip((0.0, 0.1, 0.25, 1.0), vals):
            ans, ok = primal(r, 0.75, 0.75, p)
            self.assertTrue(ok)
            self.assertAlmostEqual(ans, v, places=6)

    def test_quadratic_limit(self):
        # One binding constraint at b=0.  w_i=2sqrt(.5), L_i=.25.
        for b in (0.01, 0.001, 0.0001):
            e = dual_gain([0.5, 0.5], 1, b)
            self.assertLess(abs(e / b**2 - 1 / 128), 0.01 * b)

    def test_cover_linear_conjugate_branch(self):
        # Optimal early price exceeds P(1) for these data.
        r = np.array([0.98, 0.97])
        value = dual_gain(r, 1.0, 2.0)
        ans, ok = primal(r, 1.0, 2.0, 0.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(value, ans, places=6)
        p = 2 * 0.97 - 2 * np.sqrt(0.97 * value)
        self.assertGreater(p + 2 * p * p / 4, 2.0)

    def test_sharp_grid_threshold(self):
        r = 12 / (12 + np.arange(1, 48))
        b = 59 / 348
        self.assertEqual(dual_gain(r, 1, b - 1e-8), 0.0)
        self.assertAlmostEqual(
            dual_gain(r, 1, b + 1e-5) / 1e-10, 0.000503921, delta=5e-6
        )

    def test_exact_boundary_and_nearby(self):
        r = 12.0 / (12 + np.arange(1, 48))
        b = 59 / 348
        self.assertEqual(dual_gain(r, 1, b), 0.0)
        for ds, val, lim in local_coefficient():
            d = float(ds)
            self.assertAlmostEqual(
                dual_gain(r, 1, b + d) / d**2, float(val), delta=2e-7
            )
        self.assertLess(abs(float(val) - float(lim)), 2e-13)

    def test_near_attaining_paths(self):
        e, lo = certify("0.99", (39, 47))
        self.assertAlmostEqual(float(e), 4.89997475e-9, delta=1e-17)
        self.assertLess(abs(e - lo), 1e-27)

    def test_fixed_volume(self):
        # Uniform cap margin for seven response exponents in the gain diagnostic.
        from fractions import Fraction as F
        u, b, volume = F(12, 59), F(1, 6), F(1, 10)
        self.assertEqual(1/(1+1/u+b), F(12, 73))
        self.assertEqual(F(3, 5)*(1-volume)-volume*(1/u+b), F(19, 600))
        for g, first in [("0.98", 18), ("0.95", 4), ("0.9", 1),
                         ("0.8", 1), ("0.5", 2)]:
            bound, lower = certify(g, (first, 47))
            self.assertLess(abs(bound - lower), 1e-27)

    def test_crossing(self):
        a, b = crossing()
        self.assertLess(b[2], a[2])
        self.assertGreater(b[3], a[3])
        self.assertAlmostEqual(a[4], b[4], places=13)
        self.assertLess(b[5], a[5])
        self.assertGreater(b[6], a[6])

    def test_input_domain(self):
        for path in [[1.0, 0.1], [0.5, 0.0], [0.1, 0.7]]:
            with self.assertRaises(ValueError):
                dual_gain(path, 1, 0.1)
