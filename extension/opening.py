"""Opening-offer sensitivity. All offers are unrounded fractions of EUR 10."""
from math import log2
from scipy.optimize import brentq


def phone_opening():
    """Compare like with like within each feasible set (Section 8.1)."""
    s, b = 0.90, 0.10
    g = log2(s / 0.57)
    lam = b * g / (1 + g)

    def count(offers):
        return 125 * s * sum(x**g for x in offers)

    def block(method, n, target):
        # Solve for the final reward. Earlier offers follow the tight
        # certificate (exact) or the prescribed reciprocal slope (shifted).
        def curve(last):
            r = [last]
            for j in range(1, n):
                v = r[-1]
                if method == "exact":
                    r.append(min(1., v + b * v**(1 + g) / (1 + g)))
                else:
                    r.append(max(1., last**(-g) - j * lam)**(-1 / g))
            return r[::-1]

        last = brentq(lambda z: count(curve(z)) - target, 1.e-10, 1., xtol=1.e-15)
        return curve(last)

    for opening in ("fixed", "free"):
        prefix = [1.] if opening == "fixed" else []
        k = len(prefix)
        for method in ("exact", "shifted"):
            single = prefix + block(method, 8-k, 570-count(prefix))
            assert abs(count(single)-570) < 1.e-9 and count(single[:4]) < 350
            offers = prefix + block(method, 4-k, 350-count(prefix)) + block(method, 4, 220)
            assert all(0 < r < 1 for r in offers[k:])
            assert abs(count(offers)-570) < 1.e-9 and abs(count(offers[:4])-350) < 1.e-9
            # Include the join and, in the free design, weeks 1 to 2.
            margin = [(1+g)*(u-v)/v**(1+g) for u,v in zip(offers[k:], offers[k+1:])]
            assert min(margin) >= b - 1.e-11 and margin[3-k] > b
            if method == "shifted":
                steps = [v**(-g)-u**(-g) for u,v in zip(offers[k:], offers[k+1:])]
                assert steps[3-k] > lam
                assert all(abs(d-lam) < 1.e-11 for j,d in enumerate(steps) if j != 3-k)
            yield dict(opening=opening, method=method, s=s, b=b, gamma=g,
                       single_X4=count(single[:4]), X4=count(offers[:4]), X8=count(offers),
                       cost=1250*s*sum(r**(1+g) for r in offers), radius=min(margin),
                       **{f"r{i+1}": x for i,x in enumerate(offers)})

