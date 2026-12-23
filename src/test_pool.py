"""Regression tests for the two-boundary research solver. Run python -B -m unittest."""
from dataclasses import replace
from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from check import Day, _leftmost, _price, plan, pool, robust, sim, pair_check

D = Day(0.0, 1.0, 1.0, 0.0, 0.1, 0.05, 0.0)
E = replace(D, l=0.99)


class TestPool(TestCase):
    def fitted(self, days, marks):
        actions, calls, blocks = pool(days, marks)
        self.assertTrue(robust(days, actions))
        self.assertLessEqual(calls, 2 * len(marks) - 1)
        self.assertGreaterEqual(blocks, 1)
        x, _ = sim(days, actions)
        for date, goal in marks.items():
            self.assertGreaterEqual(x[date], goal - 1e-12)
        self.assertAlmostEqual(x[-1], marks[len(days)], delta=1e-12)
        return actions

    def test_original_13_dates(self):
        days = [D] + [E] * 11 + [D]
        actions = self.fitted(days, {13: 0.4573849236545624})
        np.testing.assert_allclose(
            actions, [0.5444325102796351] + [0.99] * 11 + [0.5], atol=1e-12, rtol=0
        )
        self.assertTrue(pair_check(days, actions))

    def test_prices_outside_binary64(self):
        # With 500 consecutive .99 floors, the inverse price needed to
        # implement u_0=.25 has magnitude above 10**990.
        t = replace(D, p=0.005)
        days = [t] + [replace(t, l=0.99)] * 500 + [t]
        desired = [0.25] + [0.99] * 500 + [0.0]
        y = sim(days, desired)[0][-1]
        result = self.fitted(days, {len(days): y})
        np.testing.assert_allclose(result, desired, rtol=0, atol=1e-11)

    def test_plateau_uses_left_edge(self):
        # The second action stays at .8 through price 1.6. Below .8, its
        # adverse depletion update is .2*z+.64, hitting the first cap
        # price .4 at z=-1.2. Thus the plateau starts at -1.2.
        days = [replace(D, b=0.0, h=0.2), replace(D, b=0.0, l=0.8)]
        goal = sim(days, [0.2, 0.8])[0][-1]

        def reaches(s):
            return sim(days, plan(days, float(_price(s))))[0][-1] >= goal

        edge = _price(_leftmost(reaches))
        self.assertAlmostEqual(float(edge), -1.2, delta=1e-13)
        np.testing.assert_allclose(self.fitted(days, {2: goal}), [0.2, 0.8], atol=1e-13)

    def test_zero_and_signed_coordinates(self):
        for q in [
            "-1e405",
            "-22.75",
            "-1",
            "-1e-70",
            "0",
            "1e-70",
            "1",
            "22.75",
            "1e405",
        ]:
            val = Decimal(q)
            actual = _price(_leftmost(lambda s: _price(s) >= val))
            self.assertGreaterEqual(actual, val)
            self.assertLessEqual(
                actual - val, max(abs(val) * Decimal("1e-16"), Decimal("1e-325"))
            )

    def test_tiny_and_large_payment_units(self):
        for a in (1.0e-70, 1.0e70):
            t = replace(D, a=a)
            self.assertAlmostEqual(self.fitted([t], {1: 0.0125})[0], 0.25, delta=1e-12)

    def test_unit_invariance_across_periods(self):
        days = [replace(D, l=0.01, k=0.1)] * 13
        expected = plan(days, 0.4)
        target = sim(days, expected)[0][-1]
        for a in (1e-70, 1.0, 1e8, 1e70):
            scaled = [replace(t, a=a) for t in days]
            got = self.fitted(scaled, {len(days): target})
            np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)
            self.assertFalse(robust(scaled, [0.5] * len(days)))

    def test_extremes_and_redundant_marks(self):
        days = [replace(D, l=0.25), replace(D, l=0.7, h=0.7), E, D]
        for u in ([d.l for d in days], [d.h for d in days]):
            path, _ = sim(days, u)
            marks = {1: path[1], 2: path[2] / 2, 3: path[3], 4: path[-1]}
            np.testing.assert_allclose(self.fitted(days, marks), u, rtol=0, atol=1e-12)
        self.assertEqual(self.fitted([D] * 3, {3: 0.0}), [0.0] * 3)

    def test_infinite_subblock_becomes_feasible_by_merge(self):
        # A .05 first mark is slack at the optimum. The second period
        # alone cannot achieve .14 from .05 with its .05 opportunity rate.
        days = [replace(D, p=0.2), D]
        u = self.fitted(days, {1: 0.05, 2: 0.14})
        self.assertGreater(sim(days, u)[0][1], 0.05)

    def test_real_multiblock_with_saturated_middle(self):
        days = [D] + [E] * 11 + [D]
        desired = [0.75] + [0.99] * 11 + [0.5]
        x, _ = sim(days, desired)
        result, calls, blocks = pool(days, {1: x[1], 13: x[-1]})
        self.assertEqual((calls, blocks), (2, 2))
        np.testing.assert_allclose(result, desired, rtol=0, atol=1e-12)

    def test_reject_bad_inputs(self):
        for days, marks in [
            ([E], {1: 0.01}),
            ([D], {1: 0.051}),
            ([D, D], {1: 0.05, 2: 0.03}),
            ([D], {}),
            ([D], {0: 0.1, 1: 0.1}),
            ([D], {1: np.nan}),
            ([replace(D, l=1.0)], {1: 0.05}),
            ([replace(D, p=0.0)], {1: 0.01}),
            ([replace(D, k=0.8)], {1: 0.01}),
        ]:
            with self.subTest(days=days, marks=marks), self.assertRaises(ValueError):
                pool(days, marks)

    def test_unsupported_full_mandate_is_not_a_negative_certificate(self):
        with self.assertRaises(ValueError):
            robust([D, replace(D, l=1.0)], [0.25, 1.0])

    def test_wrong_level_cannot_return_silently(self):
        with patch("check._leftmost", return_value=Decimal("1")), self.assertRaises(
            ArithmeticError
        ):
            pool([D], {1: 0.0125})
