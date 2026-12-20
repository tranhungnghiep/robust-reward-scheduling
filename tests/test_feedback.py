"""Scalar checks independent of the vectorized feedback calculations."""
from collections import Counter
from pathlib import Path
import math
import sys
import unittest

from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import feedback as fb


def replay(row, s, v):
    """Use the time-scale parameters instead of the fitted second share."""
    p, q, g, rho = (row[k] for k in ('p', 'q', 'gamma', 'rho'))
    T = v / (1 - v)
    L = -1 / math.log(v)
    x = d = 0.
    z = []
    for t in range(48):
        r = {'C': v, 'H': T / (t + T), 'E': math.exp(-t / L)}[s]
        unseen = (1 - p)**t
        m = p * (unseen + rho * (1 - x - unseen)) + q * x * (1 - x)
        flow = m * r**g
        d += flow * (1 - r)
        x += flow
        z.append(x)
    return z, d


class Feedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = fb.grid()
        cls.persist = fb.persistent()

    def test_counts_and_ceiling(self):
        self.assertEqual(len(self.grid), 1080)
        for g, win in zip(fb.GAMMAS, ((146, 86, 56), (142, 82, 64), (132, 84, 72))):
            self.assertEqual(Counter(r['winner'] for r in self.grid if r['gamma'] == g),
                             dict(zip(('C', 'H', 'E', 'infeasible'), (*win, 72))))
        for row in self.grid:
            rem = 1.
            for i in range(48):
                rem *= 1 - row['p'] - row['q'] * (1 - rem)
            self.assertAlmostEqual(row['ceiling'], 1-rem, places=12)
            self.assertEqual(row['target'] > 1-rem, row['winner'] == 'infeasible')

    def test_scalar_replay(self):
        for row in self.grid + self.persist:
            if row['winner'] == 'infeasible':
                self.assertEqual(row['C_D'], '')
                continue
            prev = [0.]*48
            for rule in fb.RULES:
                path, d = replay(row, rule, row[rule + '_r1'])
                self.assertAlmostEqual(path[-1], row['target'], places=11)
                self.assertAlmostEqual(path[11], row[rule + '_X12'], places=11)
                self.assertAlmostEqual(d, row[rule + '_D'], places=11)
                self.assertTrue(all(x >= y - 1e-12 for x, y in zip(path, prev)))
                prev = path
            self.assertEqual(row['winner'], max(fb.RULES, key=lambda r:row[r + '_D']))
            if row['q'] == 0:
                self.assertGreater(row['C_D'], row['H_D'])
                self.assertGreater(row['H_D'], row['E_D'])

    def test_independent_root_fits(self):
        for row in self.grid[::19] + self.persist:
            if row['winner'] == 'infeasible':
                continue
            for rule in fb.RULES:
                v = brentq(lambda w: replay(row, rule, w)[0][-1] - row['target'],
                           1e-12, 1-1e-12, xtol=1e-14)
                self.assertAlmostEqual(row[rule + '_r1'], v, places=11)
        self.assertAlmostEqual(self.persist[0]['C_r1'], .5 / (1-.95**48))
        self.assertAlmostEqual(self.persist[-1]['C_r1'], (1-.5**(1/48))/.05)


if __name__ == '__main__':
    unittest.main()
