"""Worst-case reserve gain and timing sensitivity. See Supplement S2."""
from pathlib import Path
import csv
from scipy.optimize import minimize
import math
from mpmath import mp
import numpy as np
from scipy.optimize import brentq


def dual_gain(r, g, b, lamb=0, return_pair=False):
    """Finite-grid dual, power response, interior rewards. Optional active pair (zero-based)."""
    r = np.asarray(r, dtype=float)
    if (
        r.ndim != 1
        or not np.all(np.isfinite(r))
        or not np.all(np.isfinite([g, b, lamb]))
        or np.any((r <= 0) | (r >= 1))
        or np.any(np.diff(r) > 0)
        or g <= 0
        or b < 0
        or lamb < 0
    ):
        raise ValueError(
            "Use a declining interior reward sequence, positive exponent and nonnegative slope and penalty."
        )
    n = len(r)
    u = r**g
    C = 1 + 1 / g
    P = r * C

    # Conjugate on [0,1], including its linear branch above P(1).
    def star(p):
        return p - 1 if p > C else (p / C) ** (g + 1) / g

    def A(i, p):
        # Near the minimum use the Taylor remainder directly.  The three
        # terms of the Fenchel gap otherwise cancel to machine precision.
        if p > C:
            return A(i, C) + (p - C) * (1 - u[i]) / u[i]
        z = (p - P[i]) / P[i]
        if abs(z) * (1 + g) < 0.025:
            term = 0.5 * (1 + g) * z * z
            val = term
            for k in range(3, 14):
                term *= z * (g + 2 - k) / k
                val += term
            return r[i] * val
        if p == 0:
            return r[i]
        t = p / P[i]
        return r[i] * (1 - t + t * math.expm1(g * math.log(t)) / g)

    def bounds(i, e):
        lo = 0 if r[i] <= e else brentq(lambda p: A(i, p) - e, 0, P[i], xtol=1e-15)
        hi = max(2 * C, (1 + u[i] * (e - r[i])) / (1 - u[i]) + 1)
        return lo, brentq(lambda p: A(i, p) - e, P[i], hi, xtol=1e-15)

    # Positive for an infeasible tolerance. Record a forcing pair of dates.
    def calc(e):
        m = 0
        worst = -np.inf
        js = 0
        for i in reversed(range(n)):
            l, h = bounds(i, e)
            if l >= m:
                m = l
                js = i
                ini = l
            if m - h > worst:
                worst = m - h
                w = (i, js, ini)
            if m > h:
                return worst, w
            m = m + b * star(m) - lamb
        return worst, w

    d = np.diff(P) + b * r[1:] ** (g + 1) / g
    # Treat signs that are unresolved in floating-point arithmetic as ties.
    err = 8 * np.finfo(float).eps * (P[1:] + P[:-1] + b * r[1:] ** (g + 1) / g + lamb)
    if len(r) < 2 or np.all(d - lamb <= err):
        return (0.0, None) if return_pair else 0.0
    # Bisect the square root of the tolerance to resolve quadratic onset.
    a = 0
    c = math.sqrt(max(r))
    for i in range(60):
        mid = (a + c) / 2
        if calc(mid * mid)[0] > 0:
            a = mid
        else:
            c = mid
    c = c * c
    return (c, calc(c)[1][:2]) if return_pair else c


@mp.workdps(55)
def certify(gs, pair):
    """Check a candidate binding pair at 55 digits and construct a near-attaining environment."""
    g = mp.mpf(gs)
    lam = mp.mpf(0)
    n = 48
    b = mp.mpf(1) / 6
    r = [mp.mpf(12) / (12 + i) for i in range(n)]
    u = [x**g for x in r]
    C = 1 + 1 / g
    P = [x * C for x in r]

    def z(p):
        return min(mp.mpf(1), (p / C) ** g)

    def s(p):
        return p - 1 if p > C else (p / C) ** (g + 1) / g

    def a(i, p):
        return r[i] - p + s(p) / u[i]

    H = lambda p: p + b * s(p) - lam

    def ev(i, j):
        def vec(w):
            pp = [w]
            for l in range(j - i):
                if pp[-1] <= 0:
                    return None
                pp.append(H(pp[-1]))
            return pp[::-1]

        l, h = mp.mpf(0), P[j]
        for step in range(180):
            mid = (l + h) / 2
            p = vec(mid)
            if p is None or p[0] < P[i] or a(i, p[0]) < a(j, mid):
                l = mid
            else:
                h = mid
        p = vec(h)
        return a(j, h), p

    # solve via maximal violation pair determined by fast scan elsewhere, then verify all inequalities
    i, j = pair
    e, vec = ev(i, j)
    ss = mp.mpf(0)
    for k in range(47, 0, -1):
        if a(k, P[k]) > e:
            raise ArithmeticError("inconsistent tolerance")
        l, h = mp.mpf(0), P[k]
        for _ in range(173):
            p = (l + h) / 2
            if a(k, p) > e:
                l = p
            else:
                h = p
        ss = max(ss, h)
        assert a(k, ss) <= e + mp.mpf("1e-40")
        ss = H(ss)
    # Build positive intercepts. Solve for the mass at j that closes the lead.
    mm = [mp.mpf("1e-32")] * n
    mm[i] = mp.mpf("0.0001")
    rival = [z(vec[k-i]) if i <= k <= j else u[k] for k in range(n)]
    lead = mp.mpf(0)
    for k in range(j):
        lead += (mm[k] + b*lead)*rival[k] - mm[k]*u[k]
    mm[j] = (1 + b*rival[j])*lead/(u[j] - rival[j])

    # Realize both paths at exactly 10% of opening value (Lemma S1).
    target, cap = mp.mpf(".1"), mp.mpf(".6")
    assert target*(1/min(u[1:]) + b) < cap*(1-target)
    scale = target / mp.fdot(mm, u)
    X = Y = Q = R = mp.mpf(0)
    for k, t in enumerate(rival):
        m = scale*mm[k]
        mt = m + b*max(0, Y-X)
        assert Y >= X - mp.mpf("1e-45") and 0 <= t <= 1
        assert 0 < m < cap*(1-X) and 0 < mt < cap*(1-Y)
        X += m*u[k]
        Y += mt*t
        Q += m*u[k]*r[k]
        R += mt*t*t**(1/g)
    assert max(abs(X-target), abs(Y-target)) < mp.mpf("1e-45")
    assert abs(e - (Q-R)/target) < mp.mpf("1e-27")
    return e, (Q-R)/target


def primal(r, g, b, lamb):
    """Independent constrained optimization in normalized flow variables."""
    n = len(r)
    u = r**g

    # optimize directly over normalized reference flows and lead
    def aux(z):
        x = z[:n]
        d = np.r_[0.0, z[n:], 0.0]
        m = x / u + b * d[:-1]
        y = x + np.diff(d)
        t = np.maximum(y, 0) / m
        return m, y, t

    def fun(z):
        m, y, t = aux(z)
        val = y @ t ** (1 / g) - r @ z[:n] + lamb * z[n:].sum()
        p = (1 + 1 / g) * t ** (1 / g)
        L = t ** (1 / g + 1) / g
        return val, np.r_[p - r - L / u, -np.diff(p) - b * L[1:] + lamb]

    z0 = np.r_[np.ones(n) / n, np.zeros(n - 1)]

    def cons(z):
        m, y, t = aux(z)
        return np.r_[y, m - y]

    res = minimize(
        fun,
        z0,
        method="SLSQP",
        jac=True,
        constraints=[
            {"type": "eq", "fun": lambda z: sum(z[:n]) - 1},
            {"type": "ineq", "fun": cons},
        ],
        bounds=[(1e-8, 1.0)] * n + [(0.0, 1.0)] * (n - 1),
        options={"maxiter": 1000, "ftol": 1e-11},
    )
    return -res.fun, res.success


OUT = Path(__file__).resolve().parents[1] / "results"


def crossing():
    """Two feasible policies with crossing cumulative settlement paths."""
    sample = 12 / (12 + np.arange(48))

    def metrics(r):
        X = 1 - np.cumprod(1 - 0.05 * r)
        x = np.diff(np.r_[0.0, X])
        return [X[11], X[23], X[-1], np.arange(48) @ x / X[-1], (1 - r) @ x]

    def profile(v):
        r = np.ones(48)
        r[-1] = v
        for i in range(46, 0, -1):
            r[i] = r[i + 1] + r[i + 1] ** 2 / 12 + 0.025 * (i == 40)
        return r

    v = brentq(
        lambda z: metrics(profile(z))[2] - metrics(sample)[2], 0.18, 0.19, xtol=1e-15
    )
    rival = profile(v)
    for r in [sample, rival]:
        assert (
            min(r) > 0 and max(r) <= 1 and max(np.diff(r)[1:] + r[2:] ** 2 / 12) < 1e-14
        )
    return [
        ("hyperbola", sample[-1], *metrics(sample)),
        ("crossing", v, *metrics(rival)),
    ]


@mp.workdps(65)
def local_coefficient():
    """Independent analytic sublevels for the linear 48-period example."""
    r = [mp.mpf(12) / (12 + i) for i in range(1, 48)]
    critical = mp.mpf(59) / 348
    leading = (
        r[-1] ** 2 / (2 * mp.sqrt(r[-2]) + 2 * (1 + critical * r[-1]) * mp.sqrt(r[-1]))
    ) ** 2
    rows = []
    for scale in ("1e-4", "1e-6", "1e-8", "1e-10"):
        delta = mp.mpf(scale)
        b = critical + delta
        lower, upper = mp.mpf(0), mp.mpf("1e-4")
        for _ in range(170):
            e = (lower + upper) / 2
            p = mp.mpf(0)
            for u in reversed(r):
                half_width = 2 * mp.sqrt(e * u)
                assert 0 < 2 * u - half_width and 2 * u + half_width < 2
                p = max(p, 2 * u - half_width)
                if p > 2 * u + half_width:
                    lower = e
                    break
                p += b * p * p / 4
            else:
                upper = e
        rows.append((scale, mp.nstr(upper / delta**2, 18), mp.nstr(leading, 18)))
    return rows


@mp.workdps(55)
def main():
    r = 12.0 / (12 + np.arange(1, 48))
    with (OUT / "gain.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["gamma", "c_b", "R", "lower", "difference", "first", "last", "volume"])
        for gs in ["1", "0.99", "0.98", "0.95", "0.9", "0.8", "0.5"]:
            g = float(gs)
            d = np.diff((1 + 1 / g) * r) + r[1:] ** (1 + g) / (6 * g)
            value, pair = dual_gain(r, g, 1 / 6, return_pair=True)
            if pair is None:
                assert max(d) < 0
                w.writerow([gs, 0, 0, 0, 0, "", "", 0.10])
                continue
            dates = tuple(i + 1 for i in pair)
            e, low = certify(gs, dates)
            assert abs(value - float(e)) < 1.0e-12
            w.writerow(
                [
                    gs,
                    max(d),
                    mp.nstr(e, 40),
                    mp.nstr(low, 40),
                    mp.nstr(abs(e - low), 6),
                    *dates,
                    0.10,
                ]
            )
    with (OUT / "crossing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "last_r", "X12", "X24", "Y", "mean", "D"])
        w.writerows(crossing())
    with (OUT / "gain_local.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delta", "gain_over_delta_squared", "limit"])
        w.writerows(local_coefficient())
    rng = np.random.default_rng(7210)
    with (OUT / "gain_checks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "n",
                "gamma",
                "b",
                "penalty",
                "dual",
                "primal",
                "abs_diff",
                "success",
            ]
        )
        for it in range(60):
            n = rng.integers(2, 10)
            r = np.sort(rng.uniform(0.1, 0.99, n))[::-1]
            g = rng.uniform(0.5, 2)
            b = rng.uniform(0.01, 1.5)
            penalty = rng.choice([0.0, rng.uniform(0, 0.16)])
            x = dual_gain(r, g, b, penalty)
            y, ok = primal(r, g, b, penalty)
            w.writerow([it, n, g, b, penalty, x, y, abs(x - y), int(ok)])
            assert ok and abs(x - y) < 1e-6
    print("Checked the dual, six near-attaining paths at 10% volume and 60 direct optimizations.")


if __name__ == "__main__":
    main()
