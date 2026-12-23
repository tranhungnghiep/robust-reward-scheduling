"""Enumerate tight checkpoint subsets independently of both pooling implementations."""
from scipy.optimize import brentq

from itertools import combinations


def independent(n, p, q, b, g, marks, shift):
    # enumerate every possible subset of active interim marks; no inherited pooling, no source imports
    P = p if isinstance(p, list) else [p] * n
    Q = q if isinstance(q, list) else [q] * n
    p = P[0]
    dates = sorted(marks)
    S = {1: p, **marks}
    L = b * g / (1 + g)
    cache = {}

    def block(i, j):
        if (i, j) in cache:
            return cache[i, j]

        def prop(x):
            r = []
            z = S[i]
            D = 0.0
            path = []
            for a in range(j - i):
                v = min(1.0, x)
                r.append(v)
                x = (
                    (x + b / (1 + g) * x ** (1 + g))
                    if not shift
                    else x / (max(x**g, 1 - L * x**g) ** (1 / g))
                    if x > 0
                    else 0.0
                )
                x = min(x, 1.0)
            for index, h in enumerate(reversed(r), i):
                u = h**g
                new = 1 - (1 - z) * (1 - u * (P[index] + Q[index] * z))
                D += (new - z) * (1 - h)
                z = new
                path.append(z)
            return z - S[j], D, r[::-1], path

        if S[j] < S[i] or prop(1)[0] < -1e-12:
            return None
        v = (
            brentq(lambda v: prop(v)[0], 0.0, 1.0, xtol=1e-14)
            if prop(1)[0] > 0
            else 1.0
        )
        cache[i, j] = prop(v)
        return cache[i, j]

    found = []
    for k in range(len(dates)):
        for subset in combinations(dates[:-1], k):
            d = (1,) + subset + (n,)
            r = [1.0]
            z = [0.0, p]
            D = 0
            for i, j in zip(d, d[1:]):
                a = block(i, j)
                if a is None:
                    break
                err, dd, rr, path = a
                D += dd
                r.extend(rr)
                z.extend(path)
            else:
                if any(z[t] < v - 1e-10 for t, v in S.items()):
                    continue
                if any(
                    x < 1 - 1e-11
                    and (
                        x - y < b * y ** (1 + g) / (1 + g) - 1e-10
                        or (shift and y > 0 and y ** (-g) - x ** (-g) < L - 1e-9)
                    )
                    for x, y in zip(r, r[1:])
                ):
                    continue
                found.append((D, r))
    return max(found) if found else (None, None)
