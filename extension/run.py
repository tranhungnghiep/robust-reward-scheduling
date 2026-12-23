"""Shifted schedules and paired numerical experiments."""
import csv, sys
from pathlib import Path
from itertools import product
from random import Random
from scipy.optimize import brentq
import numpy as np
from enumerate_blocks import independent
from cases import reference, frozen, phone, phone_shape

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "src"))
from robust_pool import PowerPool
from sharp import envelope, D
import runpy

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
results = root / "results"
results.mkdir(exist_ok=True)


def save(name, rows):
    rows = list(rows)
    with open(results / (name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(
            f,
            lineterminator="\n",
            fieldnames=list(dict.fromkeys(k for a in rows for k in a)),
        )
        w.writeheader()
        w.writerows(rows)
    return rows


class Shift(PowerPool):
    """Fit the shifted reciprocal participation profile using the same pooling stack."""

    def profile(self, v):
        if self.b == 0:
            return [v] * self.n
        if v == 0:
            return [0.0] * self.n
        la = self.gamma * self.factor
        return [
            max(1.0, v ** (-self.gamma) - la * (self.n - 1 - i)) ** (-1 / self.gamma)
            for i in range(self.n)
        ]


def cap_curve(b, g, N, rho):
    """Sharp excess by distance. Keep the running sum divided by A to avoid products."""
    if b == 0:
        return [0.0] * (N - 1)
    lam = b * g / (1 + g)
    alpha = 1 / g
    R = 1.0
    excess = 0.0
    values = []
    for d in range(1, N):
        R = brentq(lambda z: z * (1 + b * z / (1 + g)) ** g - R, 0.0, R, xtol=1e-15)
        P = 1 / (1 + d * lam)
        excess = (excess + rho * R * (1 + alpha - R**alpha)) / (1 - rho * R)
        # (R-P)H(P,R) is the difference of the two powers.
        E = ((R - P) * (1 + alpha + excess) - (R ** (1 + alpha) - P ** (1 + alpha))) / (
            P * (1 - P**alpha)
        )
        assert E >= -1e-11
        values.append(max(0.0, E))
    return values


def caps():
    for g, (lam, rho) in product(
        (0.25, 0.5, 1, 1.3, 2, 4), ((0.08, 1), (0.3, 0.3), (0.6, 0.2))
    ):
        b = lam * (1 + 1 / g)
        vals = cap_curve(b, g, 7, rho)
        for d, E in enumerate(vals, 1):
            high = float(envelope(D(str(g)), D(str(lam)), D(str(rho)), d))
            assert abs(E - high) < 2e-10 * (1 + high)
            yield dict(
                gamma=g,
                b=b,
                lam=lam,
                rho=rho,
                d=d,
                E=E,
                retention=1 / (1 + max(vals[:d])),
                decimal_E=high,
            )


def good(r, b, g):
    return (
        min(
            (
                x - y - b / (g + 1) * y ** (g + 1)
                for x, y in zip(r, r[1:])
                if x < 1.0 - 1.0e-13
            ),
            default=0.0,
        )
        >= -5e-11
    )


def trial(n, p, q, b, g, marks):
    Y = marks[n]
    P, Q = (p, q) if isinstance(p, list) else ([p] * n, [q] * n)
    pool = PowerPool(P, Q, g, b)
    shifted = Shift(P, Q, g, b)
    opt = pool.solve(marks)
    a = shifted.solve(marks)
    direct = shifted.solve(marks, direct=True)
    assert np.max(np.abs(np.array(direct.rewards) - a.rewards)) < 1e-8
    assert good(a.rewards, b, g) and good(opt.rewards, b, g)
    assert a.rewards[0] == 1 and min(np.array(a.path) - opt.path) > -2e-10
    assert min(a.path[i] - y for i, y in marks.items()) > -2e-10
    assert abs(a.path[-1] - Y) < 2e-10 and abs(opt.path[-1] - Y) < 2e-10
    assert max(abs(opt.path[j] - a.path[j]) for _, j, _ in a.blocks) < 2e-10
    N = max(j - max(i, 1) for i, j, _ in a.blocks)
    retention = a.deposits / opt.deposits
    # For the specified diffusion laws: secant >= -(p+q*Y), hazard nondecreasing.
    rho = max(a + c * Y for a, c in zip(P, Q))
    lb = 1 / (1 + max(cap_curve(b, g, N, rho), default=0))
    stock_lb = 1 / (1 + b * (1 - P[0]) * (1 + max(g, 1 / g)) / (2 * (1 - Y)))
    assert stock_lb <= retention + 1e-9
    assert lb - 1e-9 <= retention <= 1 + 1e-9, (lb, retention)
    opt_marks = [k for k, v in marks.items() if abs(opt.path[k] - v) < 1e-9]
    shift_marks = [k for k, v in marks.items() if abs(a.path[k] - v) < 1e-9]
    assert set(shift_marks) <= set(opt_marks)
    single = shifted.solve({1: P[0], n: Y})
    return_marks = {i: y for i, y in marks.items() if i != 1}
    opt2, _ = independent(n, p, q, b, g, return_marks, False)
    sh2, _ = independent(n, p, q, b, g, return_marks, True)
    discrepancy = max(abs(opt2 - opt.deposits), abs(sh2 - a.deposits))
    assert discrepancy < 1e-10
    return dict(
        opt=opt.deposits,
        shift=a.deposits,
        ret=retention,
        gapY=(opt.deposits - a.deposits) / Y,
        rho=rho,
        bound=lb,
        stock_bound=stock_lb,
        discrepancy=discrepancy,
        cost_premium=(opt.deposits - a.deposits) / (Y - opt.deposits),
        max_free=N,
        full=a.rewards.count(1.0),
        n_blocks=len(a.blocks),
        single_ok=all(single.path[k] >= y - 1e-10 for k, y in marks.items()),
        changed=opt_marks != shift_marks,
    )


def original(pool, Y, delay):
    n = pool.n

    def rewards(T):
        return [1.0 if i <= delay else T / (T + i - delay) for i in range(n)]

    def err(t):
        return pool.simulate(rewards(t))[0][-1] - Y

    if err(0) > 1e-13:
        return None
    t = brentq(err, 0.0, 1e6)
    r = rewards(t)
    return pool.simulate(r)[1] if good(r, pool.b, 1) else None


def dense():
    for b, q, j in product(
        [0.10, 1 / 6, 0.2, 0.50, 1.0], [0.0, 0.1, 0.15], range(10, 91)
    ):
        p = 0.05
        Y = j / 100
        row = trial(48, p, q, b, 1.0, {1: p, 48: Y})
        pool = PowerPool([p] * 48, [q] * 48, b=b)
        init = original(pool, Y, 0)
        best = None
        if j in (25, 50, 75) and b == 1 / 6:
            best = max(
                (d for k in range(47) if (d := original(pool, Y, k)) is not None),
                default=None,
            )
        yield dict(
            b=b,
            q=q,
            Y=Y,
            **row,
            original=init / row["opt"] if init else None,
            delayed=best / row["opt"] if best else None,
        )


def multi():
    for n, q0, b0, g, Y, cal in product(
        [12, 24, 48, 96],
        [0.0, 0.10, 0.15],
        [1 / 6, 0.5],
        [0.5, 1.0, 2.0],
        [0.25, 0.5, 0.75],
        [0.0, 0.65, 1.0, 1.5],
    ):
        p = 1 - 0.95 ** (48 / n)
        q = q0 * 48 / n
        b = b0 * 48 / n
        marks = {1: p, n: Y}
        if cal:
            marks.update({j * n // 4: Y * (j / 4) ** cal for j in (1, 2, 3)})
        inputs = dict(n=n, q0=q0, b0=b0, gamma=g, Y=Y, calendar=cal)
        if p + q >= 1 or q - p > b + 1e-14:
            yield dict(**inputs, status="invalid_law")
            continue
        try:
            out = trial(n, p, q, b, g, marks)
        except ValueError as e:
            if "unreachable" not in str(e):
                raise
            yield dict(**inputs, status="infeasible")
            continue
        yield dict(**inputs, status="ok", **out)


def partitions():
    for n, q0, b0, g, Y in product(
        [12, 24, 48, 96],
        [0.0, 0.10, 0.15],
        [1 / 6, 0.5],
        [0.5, 1.0, 2.0],
        [0.25, 0.5, 0.75],
    ):
        p = 1 - 0.95 ** (48 / n)
        q = q0 * 48 / n
        b = b0 * 48 / n
        pool = PowerPool([p] * n, [q] * n, g, b)
        shifted = Shift(pool.p, pool.q, g, b)
        marks = {1: p, n: Y}
        lo = pool.solve(marks)
        hi = shifted.solve(marks)
        mid = n // 2
        base = dict(n=n, q0=q0, b0=b0, gamma=g, Y=Y)
        if hi.path[mid] - lo.path[mid] > 1e-8:
            y = (hi.path[mid] + lo.path[mid]) / 2
            out = trial(n, p, q, b, g, {**marks, mid: y})
            assert out["changed"]
            yield dict(**base, case="split", mid_target=y, **out)
        # Force several meaningful deadlines. Count infeasibility.
        for level in [0.75, 0.9]:
            dates = (n // 4, n // 2, 3 * n // 4)
            targets = {**marks, **{i: Y * level ** ((n - i) / (n // 4)) for i in dates}}
            try:
                out = trial(n, p, q, b, g, targets)
            except ValueError as e:
                if "unreachable" not in str(e):
                    raise
                for method in (False, True):
                    assert (
                        independent(
                            n,
                            p,
                            q,
                            b,
                            g,
                            {i: v for i, v in targets.items() if i > 1},
                            method,
                        )[0]
                        is None
                    )
                out = dict(ret=None)
            yield dict(**base, case="early" + str(level), **out)


def heterogeneous():
    rng = Random(271828)
    for n in (8, 32, 80):
        for i in range(200):
            g = 10 ** rng.uniform(-0.6, 0.6)
            b = 10 ** rng.uniform(-1.3, 0.05)
            p = [min(0.45, 2.6 / n * rng.uniform(0.1, 1.9)) for j in range(n)]
            q = [rng.uniform(0, min(0.98 - a, b + a, 6 / n)) for a in p]
            cap = 0
            for a, v in zip(p, q):
                cap += (1 - cap) * (a + v * cap)
            Y = p[0] + rng.uniform(0.05, 0.95) * (cap - p[0])
            row = trial(n, p, q, b, g, {1: p[0], n: Y})
            yield dict(n=n, i=i, gamma=g, b=b, opening=p[0], capacity=cap, Y=Y, **row)


def summary(name, rows):
    ok = [r for r in rows if r.get("ret") is not None]
    result = dict(
        group=name,
        total=len(rows),
        feasible=len(ok),
        need_piece=sum(not r["single_ok"] for r in ok),
        different_marks=sum(r["changed"] for r in ok),
        max_discrepancy=max(r["discrepancy"] for r in ok),
    )
    for metric in ("ret", "cost_premium", "gapY"):
        for pc, v in zip(
            ("min", "p05", "median", "p95", "max"),
            np.percentile([r[metric] for r in ok], [0, 5, 50, 95, 100]),
        ):
            result[metric + "_" + pc] = v
    print(
        name,
        len(ok),
        "feasible, minimum and median retention",
        result["ret_min"],
        result["ret_median"],
        "maximum discrepancy",
        result["max_discrepancy"],
        flush=True,
    )
    return result


def experiments():
    save("cap", caps())
    data = save("dense", dense())
    assert len(data) == 1215
    groups = [summary("dense", data)]
    multirows = save("multi", multi())
    assert len(multirows) == 864 and all(r["status"] == "ok" for r in multirows)
    groups.append(summary("multi", multirows))
    assert groups[-1]["need_piece"] == 44
    stress = save("stress", partitions())
    strict = [r for r in stress if r["case"] != "split"]
    groups.append(summary("strict", strict))
    assert (
        len(strict) == 432
        and groups[-1]["feasible"] == 408
        and groups[-1]["need_piece"] == 219
    )
    assert len(stress) == 648
    hetero = save("heterogeneous", heterogeneous())
    groups.append(summary("heterogeneous", hetero))
    assert len(hetero) == 600
    for pc, ref in zip(("min", "p05", "median"), (0.81594275, 0.92478442, 0.99952871)):
        assert abs(groups[-1]["ret_" + pc] - ref) < 1e-8
    for name, rows, key in [
        ("dense", data, "b"),
        ("multi", multirows, "n"),
        ("multi", multirows, "gamma"),
        ("multi", multirows, "calendar"),
        ("stress", stress, "case"),
        ("heterogeneous", hetero, "n"),
    ]:
        for v in sorted(set(r[key] for r in rows)):
            groups.append(
                summary(f"{name}_{key}_{v}", [r for r in rows if r[key] == v])
            )
    save("summary", groups)


if __name__ == "__main__":
    from cents import audit
    construction = runpy.run_path(str(root / "sharp.py"), run_name="__main__")
    save("construction", construction["records"])
    experiments()
    for row in save("baseline", reference()):
        check = trial(48, 0.05, 0.0, 0.0, 1.0, {1: 0.05, 48: row["Y"]})
        assert abs(check["opt"] - row["b0"]) < 1e-10 and abs(check["ret"] - 1) < 1e-10
        print(row)
    save("frozen", frozen())
    phones = save("phone", phone())
    assert len(phones) == 27
    from opening import phone_opening
    opening_rows = save("phone_opening", phone_opening())
    assert len(opening_rows) == 4
    from diagnostics import campaign, band_cases, counterexample, response_stress
    stress_rows = save("response_stress", response_stress(phones))
    assert len(stress_rows) == 6
    counterexample()
    assert len(save("band_audit", band_cases())) == 4
    assert len(save("campaign", campaign(phones, cap_curve))) == 3
    assert len(save("cent_offers", audit(phones))) == 7
    for row in phones:
        if row["s"] == row["actual_s"]:
            print(row["s"], row["method"], row["single_X4"], row["cost"])
    shape = save("phone_shape", phone_shape())
    assert len(shape) == 9
    assert all(
        abs(r["error8"]) < 1e-8
        for r in shape
        if r["method"] == "refit_immediate" or r["perturb"] == 0
    )
    print("All checks passed.")
