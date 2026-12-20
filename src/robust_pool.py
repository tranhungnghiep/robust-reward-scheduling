"""Discrete robust funding frontier for power participation.

Run with python src/robust_pool.py. All balances and rewards are fractions.
Checkpoints use end-of-period counts, rewards use zero-based dates.
"""
from dataclasses import dataclass
import csv
import itertools
from math import inf, isfinite
from pathlib import Path
import random

from scipy.optimize import brentq


@dataclass(frozen=True)
class Solution:
    rewards: list
    path: list
    deposits: float
    blocks: list
    solves: int
    infeasible_blocks: int


class PowerPool:
    """Opportunities (p_i + q_i X)(1-X), power response r**gamma.

    Conditions on p,q guarantee strict order preservation. Bound b controls
    the largest permitted derivative of opportunities across all states.
    """

    def __init__(self, p, q=None, gamma=1., b=0.):
        self.p = list(map(float, p))
        self.n = len(self.p)
        self.q = [0.]*self.n if q is None else list(map(float, q))
        if not self.n or len(self.q) != self.n:
            raise ValueError("p and q must have the same positive length")
        if not (0 < gamma < inf and 0 <= b < inf):
            raise ValueError("invalid power or feedback bound")
        if any(not (0 < a and 0 <= d and a+d < 1 and d-a <= b+1e-14)
               for a, d in zip(self.p, self.q)):
            raise ValueError("opportunities outside the stated model class")
        self.gamma, self.b = gamma, b
        self.factor = b/(1+gamma)

    def G(self, r):
        return min(1., r + self.factor*r**(self.gamma+1))

    def profile(self, v):
        """Common terminal parameter. Saturate all earlier dates at first cap."""
        r = [1.]*self.n
        for i in range(self.n-1, -1, -1):
            if v >= 1:
                break
            r[i] = v
            v += self.factor*v**(self.gamma+1)
        return r

    def simulate(self, r):
        if len(r) != self.n or any(not 0 <= s <= 1 for s in r):
            raise ValueError("one reward in [0,1] per period required")
        X = [0.]
        x = D = 0.
        for a, d, s in zip(self.p, self.q, r):
            flow = (a+d*x)*(1-x)*s**self.gamma
            D += (1-s)*flow
            x += flow
            X.append(x)
        return X, D

    def _level(self, i, j, start, target):
        if target <= start:
            return 0.

        def residual(v):
            x = start
            r = self.profile(v)
            for k in range(i, j):
                x += (self.p[k]+self.q[k]*x)*(1-x)*r[k]**self.gamma
            return x-target

        # A locally infeasible block can be rescued by merging to its left.
        surplus = residual(1.)
        if surplus < -2e-14:
            return inf
        if surplus <= 0.:
            # At full capacity the root is an interval. Its left endpoint
            # makes the block's last reward exactly one.
            if self.b == 0. or j == self.n:
                return 1.
            lo, hi = 0., 1.
            for _ in range(54):
                mid = (lo+hi)/2
                if self.profile(mid)[j-1] == 1.:
                    hi = mid
                else:
                    lo = mid
            return hi
        return brentq(residual, 0., 1., xtol=1e-16, maxiter=180)

    def solve(self, marks, direct=False):
        """Solve lower interim marks and an exact terminal target.

        marks maps dates 1..n to targets and must include n. direct=True
        scans every later endpoint at each binding mark instead of pooling.
        """
        if self.n not in marks or any(not isinstance(i, int) or
                                     not 1 <= i <= self.n for i in marks):
            raise ValueError("specify valid dates and a terminal target")
        dates = [0]+sorted(marks)
        Y = [0.]
        for i in dates[1:]:
            if not 0 <= marks[i] <= marks[self.n] <= 1:
                raise ValueError("interim targets must lie in [0,terminal]")
            Y.append(max(Y[-1], marks[i]))
        K = len(marks)
        calls = infeasible = 0

        def level(i, j):
            nonlocal calls, infeasible
            calls += 1
            v = self._level(dates[i], dates[j], Y[i], Y[j])
            infeasible += int(not isfinite(v))
            return v

        stack = []
        if direct:
            i = 0
            while i < K:
                v, j = max((level(i, j), j) for j in range(i+1, K+1))
                if not isfinite(v):
                    raise ValueError("unreachable checkpoint")
                stack.append((i, j, v))
                i = j
        else:
            for j in range(1, K+1):
                i = j-1
                v = level(i, j)
                while stack and stack[-1][2] <= v:
                    i = stack.pop()[0]
                    v = level(i, j)
                if not isfinite(v):
                    raise ValueError("unreachable checkpoint")
                stack.append((i, j, v))

        r = []
        blocks = [(dates[i], dates[j], v) for i, j, v in stack]
        for i, j, v in blocks:
            r.extend(self.profile(v)[i:j])
        path, deposits = self.simulate(r)
        return Solution(r, path, deposits, blocks, calls, infeasible)


def frontier_rows():
    """H-derived targets and a separate, externally specified calendar."""
    r = [12/(12+i) for i in range(48)]
    z, d = PowerPool([.05]*48).simulate(r)
    bound = min(2*(r[i-1]-r[i])/r[i]**2 for i in range(2, 48))
    rows = []
    for b in [0., .08, .12, 1/6, 59/348, .20]:
        pool = PowerPool([.05]*48, b=b)
        for calendar, targets in [
                ('H_terminal', {48: z[-1]}),
                ('H_quarterly', {i: z[i] for i in range(3, 49, 3)}),
                ('external_terminal', {48: .50}),
                ('external_annual', {12: .23, 24: .36, 36: .44, 48: .50})]:
            for fixed in [False, True]:
                marks = dict(targets)
                if fixed:
                    marks[1] = z[1]
                sol = pool.solve(marks)
                X, s = sol.path, sol.rewards
                ref = calendar.startswith('H_')
                rows.append(dict(calendar=calendar, fixed_first=int(fixed), b=b,
                                 r0=s[0], r1=s[1], r47=s[-1], X12=X[12], X24=X[24],
                                 X36=X[36], X48=X[-1], D=sol.deposits,
                                 H_D=d if ref else '',
                                 H_feasible=int(b <= bound+1e-12) if ref else '',
                                 gain_over_H=sol.deposits-d if ref else '',
                                 blocks=len(sol.blocks), solves=sol.solves))
    return rows


def export(name, rows):
    out = Path(__file__).resolve().parents[1]/'results'
    out.mkdir(exist_ok=True)
    with (out/f'robust_pool_{name}.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _statistics():
    return dict(instances=0, infeasible_singleton=0, initial_full=0,
                compared_paths=0, max_level_reward_disagreement=0.,
                max_constraint_error=0., max_path_excess=0.,
                max_funding_shortfall=0., max_solve_ratio=0.)


def _check(pool, marks, stats):
    sol = pool.solve(marks)
    direct = pool.solve(marks, direct=True)
    stats['instances'] += 1
    stats['infeasible_singleton'] += int(sol.infeasible_blocks > 0)
    stats['initial_full'] += int(sol.rewards[0] > 1-1e-10)
    stats['max_level_reward_disagreement'] = max(
        stats['max_level_reward_disagreement'],
        max(abs(a-b) for a, b in zip(sol.rewards, direct.rewards)))
    stats['max_constraint_error'] = max(
        stats['max_constraint_error'], abs(sol.path[-1]-marks[pool.n]),
        max(y-sol.path[k] for k, y in marks.items()),
        max(pool.G(b)-a for a, b in zip(sol.rewards, sol.rewards[1:])))
    stats['max_solve_ratio'] = max(stats['max_solve_ratio'], sol.solves/(2*len(marks)-1))
    return sol


def _compare(sol, z, d, stats):
    stats['compared_paths'] += 1
    stats['max_path_excess'] = max(stats['max_path_excess'],
                                   max(a-b for a, b in zip(sol.path, z)))
    stats['max_funding_shortfall'] = max(stats['max_funding_shortfall'], d-sol.deposits)


def random_checks(count=2400, seed=334521):
    """Random instances, direct oracle and three independently drawn candidate
    profiles per instance. Only compare candidates that meet every checkpoint.
    """
    rng = random.Random(seed)
    stats = _statistics()
    for it in range(count):
        n = rng.randint(3, 16)
        g = rng.choice([.5, 1., 2.])
        b = rng.choice([0., 0., .05, .2, .5, .85])
        p = [rng.uniform(.005, .45) for _ in range(n)]
        q = [rng.uniform(0, min(.88-a, b+a)) for a in p]
        pool = PowerPool(p, q, g, b)
        dates = [k for k in range(1, n) if rng.random() < .7]+[n]
        full = pool.simulate([1.]*n)[0]
        marks = {}
        y = 0.
        for k in dates:
            fraction = rng.choice([rng.random(), rng.random(), rng.random(),
                                   1. if it % 5 == 0 else .85])
            y = marks[k] = max(y, full[k]*fraction)
        sol = _check(pool, marks, stats)
        for _ in range(3):
            weights = sorted((rng.random() for _ in range(n)), reverse=True)

            def alternative(scale):
                # Each date may have its own terminal parameter. A decreasing
                # sequence of parameters preserves the robust inequalities.
                r = []
                for i, w in enumerate(weights):
                    v = min(1., scale*w)
                    for _ in range(n-1-i):
                        if v >= 1.:
                            break
                        v = pool.G(v)
                    r.append(v)
                return r

            a = brentq(lambda s: pool.simulate(alternative(s))[0][-1]-y,
                       0., 1./weights[-1]+1., xtol=1e-15)
            z, d = pool.simulate(alternative(a))
            if abs(z[-1]-y) > 1e-10:
                raise ArithmeticError("candidate root failed")
            if all(z[k] >= v-1e-10 for k, v in marks.items()):
                _compare(sol, z, d, stats)
    return dict(experiment='random', seed=seed, **stats)


def grid_checks():
    """Each admissible grid sequence fixes a terminal target and lower marks.
    The optimized schedule can take values between grid points.
    """
    stats = _statistics()
    for b, gamma, n in itertools.product([0., .2, .6], [.5, 1., 2.], [4, 5]):
        p = [.10+.02*(i % 3) for i in range(n)]
        q = [.095+b*(i % 3)/2 for i in range(n)]
        pool = PowerPool(p, q, gamma, b)
        for seq in itertools.combinations_with_replacement([.2, .4, .6, .8, 1.], n):
            r = seq[::-1]
            if any(a+1e-12 < pool.G(v) for a, v in zip(r, r[1:])):
                continue
            z, d = pool.simulate(r)
            marks = {1: .89*z[1], n//2: .89*z[n//2], n-1: .89*z[n-1], n: z[n]}
            sol = _check(pool, marks, stats)
            _compare(sol, z, d, stats)
    return dict(experiment='grid', seed='', **stats)


if __name__ == '__main__':
    export('frontier', frontier_rows())
    checks = [random_checks(), grid_checks()]
    for row in checks:
        if row['max_solve_ratio'] > 1. or any(row[k] > 1e-10 for k in row
               if k.startswith('max_') and k != 'max_solve_ratio'):
            raise AssertionError(row)
    export('checks', checks)
