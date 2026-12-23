"""Response and exposure sensitivity for the phone campaign."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq, minimize
from math import log
from takeback import Campaign, PowerPool, radius

ROOT = Path(__file__).resolve().parents[1] / "results"


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def italian(s, lam, counts):
    g = log(s / 0.57) / log(2.0)

    def F(r):
        return r**g * np.exp(lam * (r - 0.5) * (r - 1))

    def path(t):
        r = t / (t + np.arange(8))
        return np.cumsum(s * F(r) * counts)

    assert abs(F(1) - 1) < 1.0e-12 and abs(s * F(0.5) - 0.57) < 1.0e-12
    assert g >= 0.48 and abs(lam) <= 0.25
    # e(r)=g+lam*(2*r*r-1.5*r) >= g-0.125.
    # dP/dr = (e**2+g-2*lam*r**2)/e**2 > 0 throughout [0,1].
    t = brentq(lambda t: path(t)[-1] - 570, 1e-5, 1e5)
    r = t / (t + np.arange(8))
    e = g + lam * (2 * r * r - 1.5 * r)
    P = r * (1 + 1 / e)
    L = r * F(r) / e
    rad = min((P[1:-1] - P[2:]) / L[2:])
    assert abs(path(t)[-1] - 570) < 1e-6
    return t, path(t)[3], rad


def sensitivity():
    rows = []
    for early in [100, 125, 150]:
        counts = np.array([early] * 4 + [250 - early] * 4)
        for lam in [-0.25, 0, 0.25]:
            T, v, b = italian(0.90, lam, counts)
            root = (
                brentq(lambda s: italian(s, lam, counts)[1] - 350, 0.80, 1)
                if early == 125
                else ""
            )
            rows.append(
                dict(
                    early_contacts=early,
                    late_contacts=250 - early,
                    lam=lam,
                    s=0.9,
                    T=T,
                    week4=v,
                    week8=570,
                    radius=b,
                    break_even_equal_waves=root,
                )
            )
            print(early, lam, round(v, 3), round(b, 4), root)
    write("italy-sensitivity.csv", rows)


if __name__ == "__main__":
    sensitivity()
