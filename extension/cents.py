"""Recheck posted cent amounts under the same nominal response as the fit."""
from itertools import product
from math import fsum, isclose, log2


def evaluate(s, shares):
    assert len(shares) == 8 and shares[0] == 1 and all(0 < r < 1 for r in shares[1:])
    gamma = log2(s / .57)
    expected = [125 * s * r**gamma for r in shares]
    radius = min((1 + gamma) * (u - v) / v**(1 + gamma)
                 for u, v in zip(shares[1:], shares[2:]))
    return dict(radius=radius, X4=fsum(expected[:4]), X8=fsum(expected),
                cost=10 * fsum(r * x for r, x in zip(shares, expected)))


def audit(rows):
    for row in rows:
        s, method = float(row["s"]), row["method"]
        if s != float(row["actual_s"]) or method not in ("shifted", "exact"):
            continue
        raw = tuple(float(row[f"r{i}"]) for i in range(1, 9))
        for key, value in evaluate(s, raw).items():
            assert isclose(value, float(row["planning_radius" if key == "radius" else key]), abs_tol=1e-9)
        cents = tuple(round(r * 1000) for r in raw)

        def result(kind, offers):
            stats = evaluate(s, tuple(c / 1000 for c in offers))
            return dict(s=s, source=method, posting=kind, **stats,
                        **{f"cent{i}": c for i, c in enumerate(offers, 1)})

        nearest = result("nearest", cents)
        assert nearest["radius"] < .10
        yield nearest
        if s == .90 and method == "shifted":
            # Local sensitivity check. Never substitute this plan for the continuous fit.
            choices = []
            for delta in product((-1, 0, 1), repeat=7):
                offers = (1000,) + tuple(c + d for c, d in zip(cents[1:], delta))
                test = result("local", offers)
                if test["radius"] >= .10 and test["X4"] >= 350 and 570 <= test["X8"] <= 570.10:
                    choices.append(test)
            yield min(choices, key=lambda x: x["cost"])
