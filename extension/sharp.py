"""High-precision sharpness construction and asymptotic diagnostics."""
from decimal import Decimal as D, getcontext
from math import log, isclose
from random import Random

getcontext().prec = 72
one = D(1)


def inverse(prev, gamma, ell):
    x = prev
    for _ in range(80):
        t = 1 + ell * x
        y = t**gamma
        z = x - (x * y - prev) / (y * (1 + gamma * ell * x / t))
        if abs(z - x) < D("1e-65"):
            return z
        x = z
    raise ArithmeticError("inverse did not converge")


def envelope(gamma, lam, rho, d, seed=one, start=one):
    ell, alpha = lam / gamma, one / gamma
    r, a = seed, one
    w = (
        alpha
        if seed == 1
        else start * (start**alpha - seed**alpha) / (start - seed)
    )
    cost = D(0) if start == 1 else start * (1 - start**alpha) / (start - seed)
    for _ in range(d):
        r = inverse(r, gamma, ell)
        w += ell * r ** (1 + alpha) * a
        a *= 1 - rho * r
    p = start / (1 + lam * d * start)
    return (w - a * p * (r**alpha - p**alpha) / (r - p)) / (
        cost + a * p * (1 - p**alpha) / (r - p)
    )


def near_cap(gamma, lam, rho, d, seed=one, start=one):
    # Build a nominal law on the entire unit interval and replay both paths.
    ell, alpha = lam / gamma, one / gamma
    eps = D("1e-25")
    slope = rho * (1 - eps)
    c = rho / 10
    p, q = [start], [seed - eps]
    xp, xq = c * start, c * q[0]
    # Each tuple encodes left plateau endpoint, right knot, and right value.
    laws = [(D(0), D(0), c)]
    for h in range(1, d + 1):
        p.append(start / (1 + lam * h * start))
        q.append(inverse(q[-1], gamma, ell))
        delta = xp - xq
        assert delta > 0 and q[h] > p[h]
        m = eps * delta if h < d else (1 - slope * q[h]) * delta / (q[h] - p[h])
        assert 0 < m < rho * (1 - xp)
        laws.append((xq, xp, m))
        xp += m * p[h]
        xq += (m + slope * delta) * q[h]

    def replay(shares):
        x = dep = D(0)
        for u, (left, right, v) in zip(shares, laws):
            m = (
                v + slope * (right - max(left, x))
                if x <= right
                else v * (1 - x) / (1 - right)
            )
            dep += m * u * (1 - u**alpha)
            x += m * u
        return x, dep

    # Rescale the common law to hit an externally specified terminal state.
    target = rho * D(".73") if rho < 1 else D(".90")
    scale = target / xp
    laws = [(left * scale, right * scale, v * scale) for left, right, v in laws]
    assert all(
        v > 0 and v < rho * (1 - right) and left <= right < 1 for left, right, v in laws
    )
    yp, dp = replay(p)
    assert abs(yp - target) < D("1e-63")
    yq, dq = replay(q)
    assert abs(yp - yq) < D("1e-63")
    r = [one]
    for h in range(1, d + 1):
        r.append(inverse(r[-1], gamma, ell))
        assert abs(q[h - 1] - q[h] * (1 + ell * q[h]) ** gamma) < D("1e-63")
        assert p[h - 1] >= p[h] * (1 + ell * p[h]) ** gamma
    yr, _ = replay(r)
    assert yp < yr
    # Independent telescoped cap.
    a, excess = one, D(0)
    for t in r[1:]:
        excess += rho * t * a * (one + alpha - t**alpha)
        a *= one - rho * t
    z, v = p[-1], r[-1]
    cap = (
        (v - z)
        / (z * (one - z**alpha))
        * (one + alpha - (v ** (1 + alpha) - z ** (1 + alpha)) / (v - z) + excess / a)
    )
    assert abs(cap - envelope(gamma, lam, rho, d)) < D("1e-45") * (1 + cap)
    exact = one / (1 + cap)
    err = dp / dq / exact - 1
    assert abs(err) < D("1e-17"), err
    assert dq >= dp > 0
    return dict(gamma=gamma, lam=lam, rho=rho, d=d, target=target, epsilon=eps,
                shifted=dp, exact=dq, gap=dq-dp, retention=dp/dq, relative_error=abs(err))


def pair_stress():
    rng = Random(2146)
    tested = 0
    for _ in range(5000):
        g = 10 ** rng.uniform(-0.7, 0.7)
        lam = 10 ** rng.uniform(-1.5, 0.3)
        rho, d = rng.random(), rng.randint(1, 30)
        alpha, ell = 1 / g, lam / g
        p0 = rng.uniform(0.1, 1)
        q = p0 * (1 - rng.uniform(0, 0.2))
        p = 1 / (1 / p0 + lam * d)
        P = 1 / (1 + lam * d)
        w, a, r, gain, prod = (
            max(1, alpha),
            1.0,
            1.0,
            p0 * (p0**alpha - q**alpha) / (p0 - q),
            1.0,
        )
        source = p0 * (1 - p0**alpha) / (p0 - q)
        cap, worst, minimal = alpha, gain, 1.0

        def advance(v):
            x = v
            for _ in range(12):
                t = 1 + ell * x
                x -= (x - v / t**g) / (1 + lam * x / t)
            return x

        for _ in range(d):
            q, r = advance(q), advance(r)
            worst += ell * q ** (1 + alpha) * minimal
            minimal *= 1 - rho * q
            cap += ell * r ** (1 + alpha) * a
            w += ell * r ** (1 + alpha) * a
            a *= 1 - rho * r
            gain += ell * q ** (1 + alpha) * prod
            prod *= 1 + rng.uniform(-rho, lam * (1 + alpha)) * q
        if q > p:
            tested += 1
            factor = (w / a) * (r - P) / (P * (1 - P**alpha))
            ratio = (gain / prod * (q - p) / p - (q**alpha - p**alpha)) / (
                1 - p**alpha
            )
            limit = (cap / a * (r - P) / P - (r**alpha - P**alpha)) / (
                1 - P**alpha
            )
            sink = p * (1 - p**alpha) / (q - p)
            j = p * (q**alpha - p**alpha) / (q - p)
            pair = (gain - j * prod) / (source + sink * prod)
            extremal = (worst - j * minimal) / (source + sink * minimal)
            assert max(pair, extremal, ratio) <= limit + 1e-9
            assert ratio <= factor * (1 + 1e-9)
    return tested


def large_d(g, lam, rho):
    ell, alpha = lam / g, 1 / g
    r, a, w = 1.0, 1.0, alpha
    scales = []
    for h in range(1, 100001):
        x = r
        for _ in range(7):
            t = 1 + ell * x
            x -= (x - r / t**g) / (1 + lam * x / t)
        r = x
        w += ell * r ** (1 + alpha) * a
        a *= 1 - rho * r
        if h in (10000, 100000):
            p = 1 / (1 + h * lam)
            e = (w / a * (r - p) / p - (r**alpha - p**alpha)) / (1 - p**alpha)
            scales.append(e / (h ** (rho / lam - 1) * log(h)))
    assert isclose(*scales, rel_tol=0.10), scales


if __name__ == "__main__":
    errors, records = [], []
    for g in map(D, (".25", ".5", "1", "1.3", "2", "4")):
        for lam, rho in ((".08", "1"), (".3", ".3"), (".6", ".2")):
            for d in (1, 2, 6):
                record = near_cap(g, D(lam), D(rho), d)
                records.append(record)
                errors.append(record["relative_error"])

        lam = D("1e-10")
        fact = 1
        for d in range(1, 6):
            fact *= d
            leading = (1 + one / g) * lam ** (1 - d) / (2 * fact)
            assert abs(envelope(g, lam, one, d) / leading - 1) < D("1e-7")
    print(
        f"{len(errors)} fixed-target cap replays, max relative error {max(errors):.3E}"
    )
    assert len(errors) == 54
    print("30 fixed-distance small-step checks passed")
    count = pair_stress()
    assert count == 2596
    print(f"{count} matched source and sink checks passed")
    for g in (0.5, 1, 2):
        for rho in (0.2, 0.5, 0.8):
            large_d(g, 0.5, rho)
    print("9 long-horizon scaling checks passed")
