"""Independent checks of the historical replay and paper's rounded values."""
import sys
import unittest
from itertools import accumulate
from math import fsum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from history import grid, monthly, replay, stocks


class HistoricalFlows(unittest.TestCase):
    def test_sources(self):
        total, count, panel = stocks()
        self.assertEqual(count, 44331)
        self.assertEqual(float(total), 1702868.79)
        self.assertEqual([panel[i][1] - panel[i+1][1] for i in [0, 1]], [20200, 50])
        self.assertEqual([panel[i+1][0] - panel[i][0] for i in [0, 1]], [1225, 576])
        w = monthly()
        self.assertEqual(len(w), 96)
        self.assertAlmostEqual(fsum(w), 48550.20)
        self.assertEqual(round(100 * fsum(sorted(w)[-5:]) / fsum(w), 2), 39.60)

    def test_midpoint_values(self):
        w = monthly()
        fields = ("q", "hyperbolic_24_fraction", "fixed_24_fraction")
        for T, expected in [(12, [31.74, 12.35, 25.80, 8.42]),
                            (48, [57.80, 8.48, 25.80, 12.17])]:
            row = replay(w, T)
            actual = [round(100 * row[key], 2) for key in fields] + [round(row["lag_months"], 2)]
            self.assertEqual(actual, expected)
            # Independent mean shift via area between the fixed and variable
            # cumulative deposit curves, on equal one-month steps.
            deltas = [x * (T / (T + i + .5) - row["q"]) for i, x in enumerate(w)]
            gap = list(accumulate(deltas))
            self.assertGreaterEqual(min(gap), -1e-8)
            self.assertAlmostEqual(gap[-1], 0)
            self.assertAlmostEqual(fsum(gap) / row["lifetime_deposit_btc"], row["lag_months"])

    def test_sensitivity(self):
        rows = {(r["profile"], r["phase"], r["T_months"]): r for r in grid()}
        self.assertEqual(len(rows), 24)
        for (key, phase, T), r in rows.items():
            for low, high in [
                    (rows[key, 1., T], rows[key, 0., T]),
                    (rows["ascending", phase, T], rows["descending", phase, T])]:
                self.assertLessEqual(low["q"], r["q"])
                self.assertLessEqual(r["q"], high["q"])
            self.assertGreaterEqual(r["lag_months"], 0.)
            self.assertLessEqual(r["hyperbolic_24_btc"], r["fixed_24_btc"])
