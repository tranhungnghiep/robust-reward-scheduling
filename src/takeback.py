"""Survey-anchored take-back scenarios."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize

HERE = Path(__file__).resolve().parents[1] / "results"
from robust_pool import PowerPool

N, WEEKS, CONTACTS, CAP = 1250, 8, 125, 10
ANCHOR = 0.57
MID, TOTAL = 350, 570
W = np.arange(WEEKS)


class Campaign(PowerPool):
    """Separate cohorts. The nominal opportunity bound never clips a reachable path."""

    def __init__(self, s, b):
        g = math.log(s / ANCHOR) / math.log(2)
        super().__init__([s * CONTACTS / N] * WEEKS, gamma=g, b=b)

    def simulate(self, rewards):
        flows = np.array(self.p) * np.asarray(rewards) ** self.gamma
        path = np.r_[0.0, np.cumsum(flows)]
        assert (np.array(self.p) < 0.9 * (1.0 - path[:-1])).all()
        return path, np.dot(flows, 1 - np.asarray(rewards))

    def _level(self, i, j, start, target):
        if target <= start:
            return 0.0

        def f(level):
            rewards = np.array(self.profile(level)[i:j])
            return start + np.dot(self.p[i:j], rewards**self.gamma) - target

        if f(1.0) < -1e-12:
            return math.inf
        if abs(f(1.0)) <= 1e-12:
            return 1.0
        return brentq(f, 0, 1, xtol=1e-15)


def hyperbola(pool):
    def rewards(T):
        return T / (T + W)
    T = brentq(lambda t: N * pool.simulate(rewards(t))[0][-1] - TOTAL, 1e-10, 1e6)
    return T, rewards(T)


def radius(r, g):
    return min(((1 + g) * (x - y) / y**(1 + g)
                for x, y in zip(r, r[1:]) if x < 1 and y > 0), default=math.inf)


def independent(s, b, g):
    """Cross-check by direct constrained optimization for each full prefix."""
    best = math.inf
    for k in range(1, int(TOTAL / (CONTACTS * s)) + 1):
        def rewards(z):
            return np.r_[np.ones(k), z]

        def count(z):
            return CONTACTS * s * np.cumsum(rewards(z)**g)

        def unit_cost(z):
            return CAP * CONTACTS * s * (rewards(z)**(1 + g)).sum() / TOTAL

        constraints = [
            dict(type="eq", fun=lambda z: count(z)[-1] / TOTAL - 1),
            dict(type="ineq", fun=lambda z: count(z)[3] / MID - 1),
            dict(type="ineq", fun=lambda z: z[:-1] - z[1:] - b / (1 + g) * z[1:]**(1 + g)),
        ]
        res = minimize(unit_cost, np.linspace(.60, .25, WEEKS-k),
                       bounds=[(0., 1.)] * (WEEKS-k), method="SLSQP",
                       constraints=constraints, options=dict(ftol=1e-12, maxiter=500))
        if res.success:
            assert abs(count(res.x)[-1] - TOTAL) < 1e-6
            assert count(res.x)[3] >= MID - 1e-6
            assert min(constraints[2]["fun"](res.x)) >= -1e-8
            best = min(best, res.fun * TOTAL)
    return best


def trial(s, b):
    pool = Campaign(s, b)
    g = pool.gamma
    assert abs(s * .5**g - ANCHOR) < 1e-12
    T, h = hyperbola(pool)
    hx, hd = pool.simulate(h)
    marks = {1: pool.p[0], 4: MID/N, 8: TOTAL/N}
    opt = pool.solve(marks)
    scan = pool.solve(marks, direct=True)
    assert np.max(abs(opt.path - scan.path)) < 1e-10
    assert abs(opt.deposits - scan.deposits) < 1e-10
    assert opt.rewards[0] == 1.0 and h[0] == 1.0
    assert abs(hx[-1]*N - TOTAL) < 1e-7
    assert abs(opt.path[-1]*N - TOTAL) < 1e-7
    assert opt.path[4]*N >= MID - 1e-7
    assert radius(opt.rewards, g) >= b - 1e-9
    hc, oc = (CAP * (TOTAL - N * d) for d in (hd, opt.deposits))
    err = abs(oc - independent(s, b, g))
    assert err < 1e-5
    feasible = hx[4]*N >= MID and radius(h, g) >= b
    if feasible:
        assert hc >= oc - 1e-7
    return dict(s=s, b=b, gamma=g, T=T, H_week4=N*hx[4], H_radius=radius(h, g),
                H_feasible=feasible, H_cost=hc, opt_week4=N*opt.path[4],
                opt_cost=oc, premium_pct=100*(hc/oc-1) if feasible else "",
                solver_error=err, **{f"opt_week{i+1}_euros": v*CAP
                                     for i, v in enumerate(opt.rewards)})


def slack(s):
    pool = Campaign(s, .10)
    return N * pool.simulate(hyperbola(pool)[1])[0][4] - MID


if __name__ == "__main__":
    print("Week-four break-even s", brentq(slack, .75, 1))
    rows = [trial(s, b) for s in [.75, .80, .85, .90, .95, 1.] for b in [0, .10, .20]]
    print("Max. SLSQP difference (EUR)", max(r["solver_error"] for r in rows))
    with (HERE/"takeback.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["b"] == .10:
            print(*(row[key] for key in ("s", "H_week4", "H_cost", "opt_cost", "premium_pct")))

