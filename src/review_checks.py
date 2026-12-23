"""Independent review diagnostics. Run python -B review_checks.py in this folder.
Requires NumPy and SciPy. The LP uses primal lead and
opportunity increments only, with no shadow prices, pair selection or slope
enumeration. LP bounds are normalized by the total area of the lead.
Tests use general convex penalties, some with signed offsets, to test the
mathematical assumptions beyond their usual economic interpretation.
"""
import numpy as np
from scipy.optimize import linprog, brentq
import check as grid
from check import robust
from dataclasses import dataclass


@dataclass
class Day:
    l: float
    h: float
    b: float
    a: float
    d: float
    g: float
    c: float

    def pay(self, u):
        return self.a * u**self.g + self.d * u + self.c

    def P(self, u):
        return self.g * self.a * u ** (self.g - 1) + self.d

    def H(self, z):
        x = max(
            self.l,
            min(
                self.h, (max(z - self.d, 0.0) / (self.a * self.g)) ** (1 / (self.g - 1))
            ),
        )
        v = x * z - self.pay(x)
        return z + max(-v, self.b * v)


def lp(days, u):
    n = len(u)
    f = np.array([t.pay(v) for t, v in zip(days, u)])
    p = np.array([t.P(v) for t, v in zip(days, u)])
    # variables D_0...D_n,T_0...T_n-1,W_0...W_n-1
    D, T, Z = np.split(np.eye(3 * n + 1), [n + 1, 2 * n + 1])
    eq = D[1:] - D[:-1] - u[:, None] * T - Z
    ub = np.vstack(
        [
            T - np.array([t.b for t in days])[:, None] * D[:-1],
            -T - D[:-1],
            D.sum(axis=0),
        ]
    )
    bounds = (
        [(0, 0)]
        + [(0, None)] * (n - 1)
        + [(0, 0)]
        + [(None, None)] * n
        + [(0 if v == t.l else None, 0 if v == t.h else None) for t, v in zip(days, u)]
    )
    sol = linprog(
        np.r_[np.zeros(n + 1), f, p],
        A_ub=ub,
        b_ub=np.r_[np.zeros(2 * n), 1],
        A_eq=eq,
        b_eq=np.zeros(n),
        bounds=bounds,
        method="highs",
    )
    assert sol.success
    return sol.fun, np.split(sol.x, [n + 1, 2 * n + 1])


r = np.random.default_rng(31049)


def day(k):
    l = r.choice([0, 0.1, 0.3, 0.8, 0.98])
    h = r.choice([1.0, 1.0, l, l + 0.01, r.uniform(l, 1.0)])
    return Day(
        l,
        h,
        r.choice([0, 0.1, 0.6, 1.5]),
        r.uniform(0.1, 2.0),
        r.uniform(-1, 1),
        r.choice([1.5, 3.0, 4.0, 2.5]),
        (r.uniform(-0.4, 0.5) if k % 2 == 0 else 0.0),
    )


def threshold(days, u):
    def test(tau):
        z = None
        for t, v in zip(reversed(days), reversed(u)):
            if v > t.l:
                z = t.P(v) if z is None else max(z, t.P(v))
            if z is None:
                continue
            if v < t.h and z > t.P(v) + 1.0e-13:
                return False
            z = t.H(z) - tau
        return True

    if test(0):
        return 0.0
    l, r = 0.0, 1.0
    while not test(r):
        r *= 2
    for _ in range(57):
        mid = (l + r) / 2
        if test(mid):
            r = mid
        else:
            l = mid
    return r


def verify_negative(days, u, x, fraction):
    d, t, w = x
    n = len(u)
    i = next(k for k in range(n) if u[k] < days[k].h)
    j = max(k for k in range(n) if u[k] > days[k].l)
    assert i < j
    a = 1.0e-5
    dd = np.zeros(n + 1)
    dd[i + 1 : j + 1] = 1.0
    # Strict interior approximation of limiting slope -1 preserving tie
    dd = (1 - a) * d + a * dd
    assert np.min(dd[i + 1 : j + 1]) > 0
    s = np.divide((1 - a) * t, dd[:-1], out=np.zeros(n), where=dd[:-1] > 1.0e-13)
    assert np.min(s) > -1 and all(sk < t.b + 1.0e-8 for sk, t in zip(s, days))
    s = np.minimum(s, [t.b for t in days])
    wd = (1 - a) * w + a * np.diff(
        (np.arange(n + 1) > i).astype(float) * (np.arange(n + 1) <= j).astype(float)
    )
    vmax = 1 - np.prod(1 - u)
    Y = fraction * vmax
    th = brentq(lambda z: 1 - np.prod(1 - z * u) - Y, 0, 1, xtol=1.0e-15)
    X = np.r_[0, 1 - np.cumprod(1 - u * th)]
    m = th * (1 - X[:-1])
    eta = th * 0.5
    kap = 0.5 + 0.5 * th
    for eps in 10.0 ** np.arange(-2, -14, -1):
        y = 0.0
        cost = 0.0
        base = 0.0
        leads = []
        vr = []
        for k, t0 in enumerate(days):
            mm = min(kap * (1 - y), max(eta * (1 - y), m[k] + s[k] * (y - X[k])))
            v = u[k] + eps * wd[k] / mm
            if v < t0.l - 1.0e-12 or v > t0.h + 1.0e-12:
                break
            v = min(t0.h, max(t0.l, v))
            vr.append(v)
            y += mm * v
            leads.append(y - X[k + 1])
            cost += t0.pay(v) * mm
            base += t0.pay(u[k]) * m[k]
        if (
            len(vr) == n
            and all(t.l - 1.0e-12 <= v <= t.h + 1.0e-12 for t, v in zip(days, vr))
            and cost < base - 1.0e-13
            and min(leads) >= -1.0e-12
            and max(leads) > 1.0e-12
            and abs(y - Y) < 1.0e-12
        ):
            return True
    return False


def numerical_regression():
    # Fixed 68-step global bisection in the original check.py returns all
    # ones. The small independent solve uses a target-specific bracket.
    d = grid.Day(0.0, 1.0, 1.0, 0.0, 0.1, 0.05, 0.0)
    e = grid.Day(0.99, 1.0, 1.0, 0.0, 0.1, 0.05, 0.0)
    ds = [d] + [e] * 11 + [d]

    def amount(z):
        return grid.sim(ds, grid.plan(ds, z))[0][-1]

    proper = grid.plan(ds, 1.0)
    target = amount(1.0)
    assert grid.robust(ds, proper) and grid.pair_check(ds, proper)
    answer = grid.pool(ds, {13: target})[0]
    actual = grid.sim(ds, answer)[0][-1]
    print(
        "13 dates. Target, implementation, residual:", target, actual, actual - target
    )
    assert abs(actual - target) < 1e-12
    assert np.max(np.abs(np.array(answer) - proper)) < 1e-11
    assert grid.pair_check(ds, answer)
    # An independent root, no use of the known exact level as an endpoint.
    z = brentq(lambda z: amount(z) - target, -0.2, 2.5, xtol=1.0e-14)
    print("Independent local check. Level, volume residual:", z, amount(z) - target)
    assert abs(amount(z) - target) < 1.0e-12


def stress_high_floors():
    """Exercise the grid solver with moving limits and known robust rivals."""
    from check import Day, pool, sim

    rng = np.random.default_rng(99821)
    stats = []
    for case in range(300):
        n = int(rng.integers(2, 45))
        days = []
        for _ in range(n):
            l = rng.choice([0.0, 0.2, 0.6, 0.98, 0.999, 0.99999])
            h = rng.choice([l, 1.0, 1.0, rng.uniform(l, 1)])
            p = float(rng.uniform(0.001, 0.04))
            k = float(rng.uniform(0.0, 0.08))
            b = float(rng.choice([0.1, 0.4, 1.0]))
            days.append(
                Day(l, h, rng.uniform(0.2, 1.0), rng.uniform(-0.1, 0.3), b, p, k)
            )
        z = rng.uniform(-0.4, 1.5)
        u = []
        for d in days[::-1]:
            u.append(d.opt(z))
            z = d.H(z) + rng.choice([0.0, 0.125, 0.0])
        u = u[::-1]
        x, c = sim(days, u)
        marks = {
            j: float(x[j]) * rng.choice([1.0, 1.0, 0.85])
            for j in range(1, n)
            if rng.random() < 0.35
        }
        marks[n] = float(x[n])
        assert robust(days, u)
        f, solves, _ = pool(days, marks)
        assert solves <= 2 * len(marks) - 1
        y, g = sim(days, f)
        assert all(y[j] >= v - 1e-11 for j, v in marks.items())
        stats.append([max(y - x), abs(y[-1] - x[-1]), g - c])
    print(
        "High-floor trials and max path, terminal and cost violations:",
        len(stats),
        np.max(stats, axis=0),
    )
    assert np.max(stats) < 1e-10


if __name__ == "__main__":
    N = 2400
    errs = []
    yes = zero = nonconst = 0
    samples = []
    for k in range(N):
        n = r.integers(2, 14)
        days = [day(k) for _ in range(n)]
        u = np.array([r.choice([t.l, t.h, r.uniform(t.l, t.h)]) for t in days])
        w = robust(days, u)
        v, x = lp(days, u)
        assert w == (v >= -1.0e-8), (k, w, v)
        errs.append(abs(threshold(days, u) + v))
        yes += int(w)
        zero += int(v >= -1.0e-8)
        nonconst += int(any(t.l != t.h for t in days))
        if not w and np.sum(u) > 0.25 and v < -1.0e-3 and n < 8:
            samples.append((days, u, x))
    print(
        "LP comparisons, positives by sweep, positives by LP, nonconstant bands, witness subset:",
        N,
        yes,
        zero,
        nonconst,
        len(samples),
    )
    assert max(errs) < 1.0e-8
    print("error threshold", max(errs))

    for ratio in [0.1, 0.5, 0.95]:
        subset = samples
        count = sum(verify_negative(*sample, ratio) for sample in subset)
        print(
            "Fixed-volume witnesses at fraction of supremum, attempted, reproduced:",
            ratio,
            len(subset),
            count,
        )
        assert count == len(subset)
    numerical_regression()
    stress_high_floors()
