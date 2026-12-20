"""External targets use the same full opening and feedback requirement."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from target_sensitivity import B, LAWS, N, P, TARGETS, compare, prefix_ceiling, rewards, threshold


class TargetTests(unittest.TestCase):
    def test_boundary(self):
        # Positive root of T^2 + 34T - 564 = 0 for b=1/6.
        limit = math.sqrt(853) - 17
        self.assertAlmostEqual(threshold(limit), B, places=13)
        self.assertLess(threshold(limit + .01), B)
        self.assertGreater(threshold(limit - .01), B)
        y = 1 - math.prod(1-P*r for r in rewards(limit))
        self.assertAlmostEqual(compare(0., .50)['Y_max'], y, places=12)
        self.assertEqual(compare(0., y)['feasible'], 1)
        self.assertEqual(compare(0., y+1e-6)['feasible'], 0)

    def test_depletion_by_survival_products(self):
        for y in TARGETS:
            row = compare(0., y)
            h = rewards(row['T'])
            survival = [math.prod(1-P*v for v in h[:i]) for i in range(N+1)]
            self.assertAlmostEqual(1-survival[-1], y, places=12)
            deposits = sum((1-r)*(survival[i]-survival[i+1]) for i,r in enumerate(h))
            self.assertAlmostEqual(deposits, row['D_H'], places=12)
        self.assertEqual(compare(0., .75)['full_periods'], 10)

    def test_prefix_ceiling(self):
        # Independent outward bounds for the positive root of x^2+12x=12r.
        # All computations through the survival product use integers.
        scale = 10**18
        volumes = []
        denominator = (20*scale)**N
        for k in range(1, N):
            lo = hi = scale
            s_min = s_max = 1
            for i in range(N):
                if i > k:
                    lo = math.isqrt(36*scale**2 + 12*scale*lo) - 6*scale
                    hi = math.isqrt(36*scale**2 + 12*scale*hi) - 6*scale + 1
                s_min *= 20*scale-hi
                s_max *= 20*scale-lo
            lower, upper = denominator-s_max, denominator-s_min
            self.assertAlmostEqual(prefix_ceiling(k), lower/denominator, places=14)
            if volumes:
                self.assertLess(volumes[-1][1], lower)
            volumes.append((lower, upper))
        self.assertLess(4*volumes[8][1], 3*denominator)
        self.assertGreater(4*volumes[9][0], 3*denominator)
        for k in (0, N):
            with self.assertRaises(ValueError):
                prefix_ceiling(k)

    def test_external_targets(self):
        for q in LAWS:
            group = [compare(q, y) for y in TARGETS]
            self.assertTrue(group[0]['T'] < group[1]['T'] < group[2]['T'])
            self.assertTrue(group[0]['radius'] > group[1]['radius'] > group[2]['radius'])
            for row in group:
                if q == 0 and row['Y'] == .75:
                    self.assertIsNone(row['retention'])
                else:
                    self.assertTrue(0 < row['retention'] <= 1)
        self.assertAlmostEqual(compare(0., .5)['retention'], .83290793133484, places=11)
