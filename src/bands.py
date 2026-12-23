"""One program, four classes of schedules, time-dependent policy limits."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq
from check import Day, pool, robust, sim, pair_check

ROOT = Path(__file__).resolve().parents[1]
n = 12


def compare(y=0.55, b=0.25):
    for case in ["open", "floor", "late", "event", "milestone"]:
        ds = []
        for i in range(n):
            l = 0.65 if case == "late" and i >= 9 else 0.50 if case == "floor" else 0.0
            h = 1.0
            if case == "event" and i == 9:
                l = h = 0.95
            ds.append(Day(l, h, 1.0, 0.0, b, 0.1, 0.0))
        marks = {1: 0.10, n: y}
        if case == "milestone":
            marks[4] = 0.33
        f, calls, blocks = pool(ds, marks)

        def run(kind, g):
            def act(t):
                return [
                    min(
                        d.h,
                        max(
                            d.l,
                            1.0
                            if i <= g
                            else (t if kind == "flat" else t / (t + i - g)),
                        ),
                    )
                    for i, d in enumerate(ds)
                ]

            def err(t):
                return sim(ds, act(t))[0][-1] - y

            if err(0) > 1e-12 or err(1.0 if kind == "flat" else 1e5) < -1e-12:
                return None
            t = brentq(err, 0, 1 if kind == "flat" else 1e5)
            return act(t)

        def assess(u):
            x, c = sim(ds, u)
            assert abs(x[-1] - y) < 1e-10
            if any(x[i] + 1e-10 < w for i, w in marks.items()):
                return "mark"
            if not robust(ds, u):
                return "test"
            return "pass"

        def show(kind, g, u):
            x, c = sim(ds, u)
            return dict(
                case=case,
                method=kind,
                delay=g,
                status=assess(u),
                Y=x[-1],
                Q=c,
                D=y - c,
                X4=x[4],
                blocks=blocks if kind == "pool" else "",
                solves=calls if kind == "pool" else "",
                **{f"u{i+1}": v for i, v in enumerate(u)},
            )

        for method in ["flat", "immediate", "delayed", "pool"]:
            if method == "pool":
                assert assess(f) == "pass" and pair_check(ds, f)
                yield show(method, "", f)
                continue
            rows = []
            for g in range(n - 1 if method == "delayed" else 1):
                u = run(method, g)
                if u is not None:
                    assert pair_check(ds, u) == robust(ds, u)
                    rows.append(show(method, g, u))
            passed = [r for r in rows if r["status"] == "pass"]
            assert all(r["Q"] >= sim(ds, f)[1] - 1e-9 for r in passed)
            if method == "delayed" and not passed:
                yield dict(case=case, method=method, status="none")
            else:
                yield min(passed or rows, key=lambda r: r["Q"])


if __name__ == "__main__":
    rows = list(compare())
    with (ROOT / "results/bands.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            r["case"],
            r["method"],
            r["status"],
            r.get("delay"),
            round(100 * r.get("D", 0), 5),
            r.get("blocks"),
        )
