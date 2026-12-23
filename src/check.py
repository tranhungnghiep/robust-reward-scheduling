"""Research checks of boundary decoupling and variable-band pooling.
Run python check.py. No file or network inputs. Python 3.10, numpy, scipy.
"""
from itertools import product
from math import isfinite, log, expm1, ulp
from decimal import Decimal, MAX_EMAX, MIN_EMIN, localcontext
import numpy as np
from scipy.optimize import brentq
from dataclasses import dataclass


@dataclass
class Day:
    l: float
    h: float
    a: float
    d: float
    b: float
    p: float
    k: float

    def pay(self, u):
        return u * (self.a * u + self.d)

    def P(self, u):
        return 2 * self.a * u + self.d

    def opt(self, z):
        return min(self.h, max(self.l, (z - self.d) / (2 * self.a)))

    def update(self, z, u):
        pay = self.pay(u)
        c = u * z - pay
        # The second branch avoids cancellation when u is close to one.
        return z + self.b * c if c >= 0 else (1 - u) * z + pay

    def H(self, z):
        return self.update(z, self.opt(z))

    def step(self, x, u):
        return x + (self.p + self.k * x) * (1 - x) * u


def robust(days, u):
    if any(not 0 <= t.l <= t.h <= 1 or t.l == 1 for t in days):
        raise ValueError(
            "robustness test requires valid bands with lower bounds below 1"
        )
    if len(days) != len(u) or any(not t.l <= v <= t.h for t, v in zip(days, u)):
        return False
    # No acceleration can start during a saturated prefix. Avoid propagating
    # ever larger prices across it when many successive caps are binding.
    start = next((i for i, (t, v) in enumerate(zip(days, u)) if v < t.h), len(days))
    z = None
    for i in range(len(days) - 1, start - 1, -1):
        t, v = days[i], u[i]
        p = t.P(v)
        if v > t.l:
            z = p if z is None else max(z, p)
        if z is None:
            continue
        cost = t.pay(v)
        if not all(map(isfinite, (z, p, cost))):
            raise ArithmeticError("nonfinite certificate price")
        if v < t.h and z > p:
            # Allow roundoff in the price interval, independent of cash
            # units. Project a numerical tie before propagating it.
            if z - p > 32 * max(ulp(z), ulp(p), ulp(cost)):
                return False
            z = p
        if i > start:
            # On a certified reference u, C(z)=u*z-psi(u).
            c = v * z - cost
            z = z + t.b * c if c >= 0 else (1 - v) * z + cost
    return True


def pair_check(days, u):
    # Different implementation. Enumerate every start, stop and endpoint
    # combination for the spatial slopes. Work forward in lead units.
    worst = 0.0
    for i, t in enumerate(days):
        if u[i] >= t.h:
            continue
        for j in range(i + 1, len(days)):
            if u[j] <= days[j].l:
                continue
            for slopes in product(*[(-1.0, r.b) for r in days[i + 1 : j + 1]]):
                cost = t.P(u[i])
                delta = 1.0
                for k, s in enumerate(slopes, i + 1):
                    cost += delta * s * days[k].pay(u[k])
                    delta *= 1 + s * u[k]
                cost -= delta * days[j].P(u[j])
                worst = min(worst, cost)
    return worst >= -1e-10


def plan(days, z):
    us = []
    for t in days[::-1]:
        us.append(t.opt(z))
        z = t.H(z)
    return us[::-1]


def sim(days, u, x=0.0):
    path = [x]
    cost = 0.0
    for t, v in zip(days, u):
        y = t.step(x, v)
        cost += (y - x) * (t.a * v + t.d)
        x = y
        path.append(x)
    return np.array(path), cost


# Prices can span hundreds of decades even on a short grid. Use an
# order-preserving coordinate, linear within each decade. Zero and the
# central interval [-1,1] are represented exactly.
def _price(s):
    t = abs(s)
    if t <= 1:
        return s
    k = int(t)
    return (1 + 9 * (t - k)).scaleb(k - 1).copy_sign(s)


def _leftmost(reaches):
    """Invert a continuous monotone profile, preserving the lower edge of ties.

    The caller handles the all-floor and unreachable cases first. Bounds are
    local to this solve. The returned coordinate is common to every block.
    """
    zero = Decimal(0)
    if reaches(zero):
        lo, hi = Decimal(-1), zero
        while reaches(lo):
            hi, lo = lo, 2 * lo
            if -lo > MAX_EMAX // 2:
                raise ArithmeticError("negative price outside decimal range")
    else:
        lo, hi = zero, Decimal(1)
        while not reaches(hi):
            lo, hi = hi, 2 * hi
            if hi > MAX_EMAX // 2:
                raise ArithmeticError("positive price outside decimal range")

    # Maintain an infeasible lower endpoint and a feasible upper endpoint.
    # Stopping on the volume residual alone can select the middle of a tie.
    step = Decimal("1e-21")
    tiny = Decimal("1e-325")
    while True:
        mid = (lo + hi) / 2
        if mid == lo or mid == hi or hi - lo <= step * max(abs(hi), abs(lo), tiny):
            return hi
        if reaches(mid):
            hi = mid
        else:
            lo = mid


def pool(days, marks, *, atol=1e-11):
    """Solve a quadratic variable-band instance and certify the returned fit.

    Dates in marks are one-based. The final mark is an equality. Arithmetic
    failures are distinct from infeasible targets. atol bounds absolute state
    error in the original units, including after all blocks have been joined.
    """
    n = len(days)
    if not n or n not in marks:
        raise ValueError("an exact terminal mark is required")
    if not isfinite(atol) or atol < 0:
        raise ValueError("invalid state tolerance")
    if any(
        not isinstance(i, (int, np.integer)) or not 1 <= i <= n or not 0 <= y <= 1
        for i, y in marks.items()
    ):
        raise ValueError("invalid mark or date")
    if any(y == 1 for y in marks.values()):
        raise ValueError("the stock cap excludes full uptake")
    for t in days:
        if not (
            0 <= t.l <= t.h <= 1
            and t.l < 1
            and t.a > 0
            and t.b >= 0
            and all(map(isfinite, (t.a, t.b, t.d, t.p, t.k)))
        ):
            raise ValueError("invalid band or model coefficient")
        # M=(p+kx)(1-x). Its derivative ranges between k-p and -k-p.
        if not (
            0 < t.p < 1
            and 0 <= t.p + t.k <= 1
            and -1 <= t.k - t.p <= t.b + 2 * ulp(max(t.k, t.p, t.b))
        ):
            raise ValueError("opportunity law outside the grid class")
    with localcontext() as ctx:
        ctx.prec = 40
        ctx.Emax, ctx.Emin = MAX_EMAX, MIN_EMIN
        return _pool(days, marks, atol)


def _pool(days, marks, atol):
    n = len(days)

    # The price recursion uses Decimal. State paths are evaluated using the
    # same binary64 transitions as sim(). No floating infinite price goes
    # through the recursion. The two sentinels denote different block cases.
    def dec(x):
        return Decimal.from_float(float(x))

    prices = [Day(*(dec(v) for v in (t.l, t.h, t.a, t.d, t.b)), t.p, t.k) for t in days]
    bottom, miss = Decimal("-Infinity"), Decimal("Infinity")
    floors = [t.l for t in days]
    caps = [t.h for t in days]

    def actions(i, j, s):
        if s == bottom:
            return floors[i:j]
        if s == miss:
            return caps[i:j]
        z = _price(s)
        a = []
        # Global coordinate, even when fitting a proper subblock.
        for k in range(n - 1, i - 1, -1):
            t = prices[k]
            v = t.opt(z)
            if k < j:
                a.append(float(v))
            if k > i:
                z = t.update(z, v)
        return a[::-1]

    def endpoint(i, j, s):
        x = y[i]
        for k, v in enumerate(actions(i, j, s), i):
            x = days[k].step(x, v)
        if not isfinite(x):
            raise ArithmeticError("nonfinite block state")
        return x

    # Only allow roundoff at an extreme. Do not hide an infeasible goal
    # behind the (usually larger) final residual tolerance.
    def rounding(a, b):
        return min(atol, 8 * max(ulp(a), ulp(b)))

    y = {0: 0.0}
    x = 0.0
    for i, t in enumerate(days, 1):
        x = t.step(x, t.l)
        if i not in marks:
            continue
        target = float(marks[i])
        if i == n and target < x - rounding(x, target):
            raise ValueError("target below mandatory floor")
        if i == n or target > x:
            x = y[i] = max(target, x)

    calls = 0

    def fit(i, j):
        nonlocal calls
        calls += 1
        low, high = endpoint(i, j, bottom), endpoint(i, j, miss)
        if y[j] > high + rounding(high, y[j]):
            return miss
        goal = min(y[j], high)
        if low >= goal:
            s = bottom
        else:
            s = _leftmost(lambda v: endpoint(i, j, v) >= goal)
        if abs(endpoint(i, j, s) - y[j]) > atol:
            raise ArithmeticError(f"unresolved block ({i}, {j}]")
        return s

    stack = []
    i = 0
    for j in list(y)[1:]:
        left = i
        s = fit(left, j)
        while stack and stack[-1][-1] <= s:
            left = stack.pop()[0]
            s = fit(left, j)
        if s == miss:
            raise ValueError("target above attainable ceiling")
        stack.append((left, j, s))
        i = j

    u = [v for i, j, s in stack for v in actions(i, j, s)]
    path, _ = sim(days, u)
    if (
        not np.all(np.isfinite(path))
        or any(path[i] < target - atol for i, target in marks.items())
        or any(abs(path[j] - y[j]) > atol for _, j, _ in stack)
        or abs(path[-1] - marks[n]) > atol
    ):
        raise ArithmeticError("joined state path misses a required mark")
    if not robust(days, u):
        raise ArithmeticError("returned controls failed the robustness test")
    return u, calls, len(stack)


def random_day(r):
    l = r.choice([0.0, 0.05, 0.18, 0.35, 0.6, 0.78])
    h = r.choice([l, 1.0, 1.0, r.uniform(l, 1.0)])
    b = r.choice([0.0, 0.07, 0.25, 0.6])
    p = r.uniform(0.02, 0.24)
    k = r.uniform(0, min(p + b, 0.9 - p))
    return Day(l, h, r.uniform(0.2, 0.85), r.uniform(0, 0.15), b, p, k)


def trial():
    r = np.random.default_rng(221226)
    passed = bad = rise = multi = ties = 0
    for it in range(3000):
        days = [random_day(r) for _ in range(r.integers(2, 9))]
        u = [r.choice([t.l, t.h, r.uniform(t.l, t.h)]) for t in days]
        ok = robust(days, u)
        assert ok == pair_check(days, u)
        passed += int(ok)
        bad += int(not ok)
    # Build known robust rivals with downward price jumps and exact targets.
    # Check dominance at every date, not just at target dates.
    maxlead = maxloss = maxerr = 0.0
    for it in range(800):
        n = r.integers(3, 12)
        days = [random_day(r) for _ in range(n)]
        u = []
        z = r.uniform(-0.1, 1.6)
        for t in days[::-1]:
            u.append(t.opt(z))
            z = t.H(z) + r.choice([0.0, 0.0, r.uniform(0.02, 0.6)])
        u = u[::-1]
        assert robust(days, u)
        x, c = sim(days, u)
        marks = {
            i: x[i] * r.choice([1.0, 1.0, r.uniform(0.05, 1.0)])
            for i in range(1, n)
            if r.random() < 0.72
        }
        marks[n] = x[n]
        f, _, m = pool(days, marks)
        assert robust(days, f)
        path, cost = sim(days, f)
        assert all(path[i] + 1.0e-9 >= v for i, v in marks.items())
        maxlead = max(maxlead, max(path - x))
        maxerr = max(maxerr, abs(path[-1] - x[-1]))
        maxloss = max(maxloss, cost - c)
        multi += int(m > 1)
        rise += int(np.any(np.diff(f) > 1e-7))
        ties += int(abs(cost - c) < 1e-9)
    print(
        "Robustness vs all pairs and slope corners:",
        passed,
        "pass",
        bad,
        "fail, 0 mismatches",
    )
    print(
        "800 comparisons:", multi, "multiblock,", rise, "with rises,", ties, "cost ties"
    )
    print("Max path, cost and terminal violations:", maxlead, maxloss, maxerr)
    assert max(maxlead, maxloss, maxerr) < 1.0e-8


def gap():
    def run(u):
        x = [0.0]
        for i, v in enumerate(u):
            y = x[-1]
            m = (0.1 * (1 - y), 0.9 * (1 - y), min(0.05 + 0.1 * y, 0.9 * (1 - y)))[i]
            x.append(y + m * v)
        return np.array(x), np.dot(np.diff(x), u)

    x, c = run([0.32, 0.9, 0.2])
    t, _ = run([0.33, 0.9])
    v = (x[-1] - t[-1]) / (0.05 + 0.1 * t[-1])
    y, d = run([0.33, 0.9, v])
    print(
        "Fixed bridge: last participation, path lead, expense change:", v, y - x, d - c
    )
    assert d < c and min(y - x) > -1e-12 and abs(y[-1] - x[-1]) < 1.0e-12


def continuous():
    H, q, b, lam = 12.0, 0.5, 0.25, 0.1
    dur = 2 * (1 / q - 1) / b
    area = 2 * log(1 / q) / b
    A = 2 + area + 2 * q
    Y = -expm1(-lam * A)
    print(
        "Effort, terminal fraction, both-boundary range:",
        A,
        Y,
        [-expm1(-lam * (area + c * (H - dur))) for c in [q, 1]],
    )
    print("Grid steps, ceiling length, floor length, mean absolute midpoint error")
    for n in [12, 48, 192, 768, 3072]:
        h = H / n
        p = -expm1(-lam * h)
        days = [Day(q, 1.0, 1.0, 0.0, b * h, p, 0.0)] * n
        # The terminal shadow price can be below the participation floor's
        # cash share. Use the actual clipped-conjugate recursion.
        root = brentq(lambda z: sim(days, plan(days, z))[0][-1] - Y, 0.0, 2.0)
        f = plan(days, root)
        assert robust(days, f)
        t = (np.arange(n) + 0.5) * h
        ref = 1 / (1 + np.clip(b * (t - 2), 0, 2) / 2)
        e = np.mean(np.abs(ref - f))
        print(n, f.count(1.0) * h, f.count(q) * h, e)
    assert e < 1.0e-4


def enumeration():
    # Independent source of robust comparators. Enumerate every menu vector
    # and use the pair oracle (not prices) to select the robust ones.
    days = [
        Day(l, h, 1.0, 0.0, 0.22, p, k)
        for l, h, p, k in [
            (0.1, 1.0, 0.16, 0.31),
            (0.1, 0.8, 0.12, 0.06),
            (0.55, 0.55, 0.09, 0.3),
            (0.05, 0.85, 0.2, 0.05),
            (0.08, 0.92, 0.13, 0.32),
            (0.28, 0.75, 0.15, 0.1),
        ]
    ]
    menu = [np.unique(np.linspace(t.l, t.h, 5)) for t in days]
    total = ok = strict = 0
    worst = 0.0
    for u in product(*menu):
        total += 1
        if not pair_check(days, u):
            continue
        ok += 1
        x, c = sim(days, u)
        marks = {2: 0.93 * x[2], 4: 0.95 * x[4], 6: x[-1]}
        f, _, _ = pool(days, marks)
        path, cost = sim(days, f)
        assert pair_check(days, f)
        worst = max(
            worst,
            max(path - x),
            cost - c,
            abs(path[-1] - x[-1]),
            max(y - path[i] for i, y in marks.items()),
        )
        strict += int(c - cost > 1.0e-9)
    print(
        "Enumerated, robust, strictly improved, max violation:",
        total,
        ok,
        strict,
        worst,
    )
    assert ok and strict and worst < 1.0e-8


if __name__ == "__main__":
    gap()
    continuous()
    trial()
    enumeration()
