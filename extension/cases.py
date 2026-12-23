"""Local nonlinear comparison, relaxed feedback constraint and fixed-policy replays."""
from enumerate_blocks import independent
from scipy.optimize import brentq, minimize
import numpy as np


def reference():
    p = 0.05
    b = 1 / 6
    n = 48

    def solve(Y, k):
        left = (1 - p) ** k

        def calc(r):
            x = 1 - left * np.cumprod(1 - p * r)
            return x, np.dot(r, np.diff(x, prepend=1 - left))

        def diff(r):
            return r[:-1] - r[1:] - b / 2 * r[1:] ** 2

        initial = np.repeat((1 - ((1 - Y) / left) ** (1 / (n - k))) / p, n - k)
        fit = minimize(
            lambda r: calc(r)[1],
            initial,
            method="SLSQP",
            bounds=[(0, 1)] * (n - k),
            constraints=[
                dict(type="eq", fun=lambda r: calc(r)[0][-1] - Y),
                dict(type="ineq", fun=diff),
            ],
            options=dict(ftol=2e-10, maxiter=500),
        )
        if not fit.success:
            u = 1.0
            for j in range(k, n):
                left *= 1 - p * u
                u = 2 * u / (1 + np.sqrt(1 + 2 * b * u))
            assert 1 - left < Y
            return None
        assert abs(calc(fit.x)[0][-1] - Y) < 1e-8 and min(diff(fit.x)) >= -1e-8
        return Y - fit.fun - (1 - left)

    for Y in [0.25, 0.5, 0.75]:
        o, r = independent(n, p, 0, b, 1, {n: Y}, False)
        a, t = independent(n, p, 0, b, 1, {n: Y}, True)
        zero, z = independent(n, p, 0, 0, 1, {n: Y}, False)
        assert np.ptp(z[1:]) < 1e-13 and o <= zero + 1e-12
        fits = {k: solve(Y, k) for k in range(1, n - 1) if 1 - (1 - p) ** k < Y}
        score, prefix = max((x, k) for k, x in fits.items() if x is not None)
        assert abs(score - o) < 1e-8
        yield dict(
            Y=Y,
            opt=o,
            shift=a,
            ret=a / o,
            cost_premium=(o - a) / (Y - o),
            b0=zero,
            opt_over_b0=o / zero,
            b0_rate=z[1],
            max_price_diff=max(abs(np.subtract(r, t))),
            NLP=score,
            NLP_error=abs(score - o),
            prefix=prefix,
            attempted=len(fits),
            infeasible=sum(v is None for v in fits.values()),
        )


def frozen():
    for Y in [0.25, 0.5, 0.75]:
        for method, b, shift in [
            ("exact", 1 / 6, False),
            ("shifted", 1 / 6, True),
            ("b0", 0, False),
        ]:
            _, r = independent(48, 0.05, 0, b, 1, {48: Y}, shift)
            for p in [0.04, 0.05, 0.06]:
                actual = 1 - np.prod(1 - p * np.array(r))
                if p == 0.05:
                    assert abs(actual - Y) < 1e-10
                yield dict(Y=Y, method=method, p=p, actual=actual, error=actual - Y)


def phone():
    for s in [0.8, 0.9, 0.95]:
        g = np.log2(s / 0.57)
        for method, b, shift in [
            ("exact", 0.1, False),
            ("shifted", 0.1, True),
            ("b0", 0, False),
        ]:

            def curve(n, target):
                def vals(r):
                    a = [r]
                    for k in range(n - 1):
                        t = a[-1]
                        a.append(
                            min(
                                1.0,
                                (t**-g - b * g / (1 + g)) ** (-1 / g)
                                if shift
                                else t + b * t ** (1 + g) / (1 + g),
                            )
                        )
                    return np.array(a[::-1])

                t = brentq(
                    lambda t: 125 * s * sum(vals(t) ** g) - target, 1e-9, 1, xtol=1e-15
                )
                return vals(t)

            r = np.r_[1.0, curve(3, 350 - 125 * s), curve(4, 220)]
            single = np.r_[1.0, curve(7, 570 - 125 * s)]
            single_X4 = 125 * s * sum(single[:4] ** g)
            radius = min((g + 1) * (r[1:-1] - r[2:]) / r[2:] ** (1 + g))
            assert single_X4 < 350 and radius >= b - 1e-10
            if shift:
                assert min(np.diff(r[1:] ** (-g))) >= g * b / (1 + g) - 1e-10
            for actual in [0.8, 0.9, 0.95]:
                counts = 125 * actual * r ** np.log2(actual / 0.57)
                X4, X8 = sum(counts[:4]), sum(counts)
                if s == actual:
                    assert abs(X4 - 350) < 1e-9 and abs(X8 - 570) < 1e-9
                yield dict(
                    s=s,
                    gamma=g,
                    method=method,
                    b=b,
                    actual_s=actual,
                    single_X4=single_X4,
                    planning_radius=radius,
                    replay_radius=min((1 + np.log2(actual/.57)) * (r[1:-1]-r[2:])
                                      / r[2:]**(1 + np.log2(actual/.57))),
                    X4=X4,
                    X8=X8,
                    error4=X4 - 350,
                    error8=X8 - 570,
                    cost=10 * np.dot(counts, r),
                    **{f"r{i+1}": v for i, v in enumerate(r)},
                )


def phone_shape():
    s = 0.90
    gamma = np.log2(s / 0.57)

    def run(g, perturb, r):
        return 125 * s * np.cumsum(r**g * np.exp(perturb * (r - 0.5) * (r - 1)))

    def shift(i, j, total):
        def act(c):
            return (
                1 + np.maximum(0, c + np.arange(i, j) * 0.10 * gamma / (1 + gamma))
            ) ** (-1 / gamma)

        return act(brentq(lambda c: run(gamma, 0, act(c))[-1] - total, -10, 100))

    def immediate(lam):
        def act(T):
            return T / (T + np.arange(8))

        return act(brentq(lambda T: run(gamma, lam, act(T))[-1] - 570, 0.001, 1000))

    a = np.r_[1.0, shift(1, 4, 350 - 125 * s), shift(4, 8, 220)]
    for lam in [-0.25, 0, 0.25]:
        for method, r in [
            ("refit_immediate", immediate(lam)),
            ("frozen_immediate", immediate(0)),
            ("frozen_piece", a),
        ]:
            path = run(gamma, lam, r)
            e = gamma + lam * (2 * r * r - 1.5 * r)
            P = r * (1 + 1 / e)
            L = r ** (1 + gamma) * np.exp(lam * (r - 0.5) * (r - 1)) / e
            radius = min((P[1:-1] - P[2:]) / L[2:])
            yield dict(
                perturb=lam,
                method=method,
                week4=path[3],
                week8=path[-1],
                error4=path[3] - 350,
                error8=path[-1] - 570,
                radius=radius,
            )
