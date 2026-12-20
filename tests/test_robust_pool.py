"""Reproducible checks for the robust checkpoint algorithm."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from robust_pool import PowerPool, frontier_rows, grid_checks, random_checks


class TestRobustPool(unittest.TestCase):
    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            PowerPool([.1], [.3], b=.1)
        with self.assertRaises(ValueError):
            PowerPool([.1], [.95], b=1.)
        pool = PowerPool([.1]*3)
        for marks in [{}, {1: .15, 3: .20}, {3: .7}, {2: .18, 3: .16}]:
            for direct in [True, False]:
                with self.assertRaises(ValueError):
                    pool.solve(marks, direct=direct)

    def test_saturation_zero_tail_and_redundancy(self):
        pool = PowerPool([.1]*5, gamma=.5, b=.55)
        full = pool.simulate([1.]*5)[0]
        for direct in [True, False]:
            z = pool.solve({1: full[1], 2: full[2], 3: .10, 5: full[2]},
                           direct=direct)
            self.assertEqual(z.rewards, [1., 1., 0., 0., 0.])
            self.assertEqual(pool.solve({5: 0.}, direct).rewards, [0.]*5)
            self.assertEqual(pool.solve({5: full[-1]}, direct).rewards, [1.]*5)

    def test_backward_arcs_and_rescued_singleton(self):
        pool = PowerPool([.1]*4, [.14]*4, gamma=2, b=.3)
        sol = pool.solve({1: .001, 2: .01, 3: .02, 4: .24})
        self.assertGreater(sol.infeasible_blocks, 0)
        self.assertEqual(sol.solves, 7)
        self.assertEqual(len(sol.blocks), 1)
        self.assertAlmostEqual(sol.path[-1], .24)
        for a, v in zip(sol.rewards, sol.rewards[1:]):
            self.assertAlmostEqual(a, min(1., v+.10*v**3), places=12)

    def test_equal_levels_share_one_block(self):
        # Exact binary fractions give identical levels on the first two blocks.
        pool = PowerPool([.5]*3)
        fit = pool.solve({1: .25, 2: 7/16, 3: 7/16})
        self.assertEqual(fit.blocks, [(0, 2, .5), (2, 3, 0.)])
        self.assertEqual(fit.path, [0., .25, 7/16, 7/16])

    def test_absorbed_marks_survive_saturated_refit(self):
        # Three decreasing levels precede a locally unreachable last mark.
        pool = PowerPool([.125]*4, b=.5)
        marks = {1: .125, 2: .19, 3: .215}
        old = pool.solve({**marks, 4: .215})
        self.assertEqual(len(old.blocks), 4)
        fit = pool.solve({**marks, 4: .35})
        self.assertGreater(fit.infeasible_blocks, 0)
        self.assertEqual(len(fit.blocks), 1)
        self.assertEqual(fit.rewards[0], old.rewards[0])
        self.assertEqual(fit.rewards[0], 1.)
        self.assertGreater(fit.blocks[0][2], old.blocks[0][2])
        for i, target in marks.items():
            self.assertGreaterEqual(fit.path[i], target)
            self.assertGreaterEqual(fit.rewards[i-1], old.rewards[i-1])
        self.assertAlmostEqual(fit.path[-1], .35, places=13)

    def test_independent_closed_form(self):
        # With b=0 and no state feedback, inverse survival gives the
        # constant reward in each binding window without a root solve.
        for gamma in [.5, 1., 2.]:
            pool = PowerPool([.05]*48, gamma=gamma)
            marks = {12: .23, 24: .36, 36: .44, 48: .50}
            sol = pool.solve(marks)
            x, deposits = 0., 0.
            for stop, y in marks.items():
                expected = ((1-((1-y)/(1-x))**(1/12))/.05)**(1/gamma)
                for r in sol.rewards[stop-12:stop]:
                    self.assertAlmostEqual(r, expected, places=12)
                deposits += (y-x)*(1-expected)
                x = y
            self.assertAlmostEqual(sol.deposits, deposits, places=12)

    def test_reporting(self):
        rows = frontier_rows()
        self.assertEqual(len(rows), 48)
        for row in rows:
            if row['fixed_first']:
                self.assertAlmostEqual(row['r0'], 1.)
            if row['calendar'].startswith('external'):
                self.assertAlmostEqual(row['X48'], .5)
            if row['calendar'] == 'H_quarterly' and row['fixed_first']:
                self.assertAlmostEqual(row['H_D'], .2646665, places=6)
                if row['b'] == 1/6:
                    self.assertAlmostEqual(row['gain_over_H'], .0000645853, places=9)
                if row['b'] == .2:
                    self.assertEqual(row['H_feasible'], 0)

    def test_diagnostics(self):
        for row in [grid_checks(), random_checks(64)]:
            self.assertGreater(row['compared_paths'], 0)
            self.assertGreater(row['infeasible_singleton'], 0)
            self.assertLessEqual(row['max_solve_ratio'], 1.)
            for key in ['max_level_reward_disagreement', 'max_constraint_error',
                        'max_path_excess', 'max_funding_shortfall']:
                self.assertLess(row[key], 1e-10)


if __name__ == '__main__':
    unittest.main()
