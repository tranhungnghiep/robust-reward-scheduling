"""Historical weights for a hypothetical sharing rule. All inputs are local."""
import csv
from decimal import Decimal
from itertools import accumulate
from math import fsum, isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def read_csv(filename):
    with (ROOT / "data" / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stocks():
    """Keep the two unsynchronized stock sources separate."""
    rows = read_csv("aggregates.csv")
    vintage = {r["creation_vintage"]: Decimal(r["p2pk_btc"]) for r in rows
               if r["source"] == "faycal2026data" and r["block_height"] == "978959"}
    total = vintage.pop("all")
    assert sum(vintage.values()) == total == Decimal("1702868.79")
    assert total - vintage["2012+"] == Decimal("1690600.40")
    count, = [int(r["p2pk_outputs"]) for r in rows if r["p2pk_outputs"]]
    assert count == 44331
    panel = sorted((int(r["block_height"]), int(r["p2pk_btc"])) for r in rows
                   if r["source"] == "kumar2026data")
    assert panel == [(978255, 1714469), (979480, 1694269), (980056, 1694219)]
    assert len(vintage) + len(panel) + 1 == len(rows) == 8
    return total, count, panel


def monthly():
    from fetch_history import OUT, validate
    if not OUT.is_file():
        raise FileNotFoundError("Missing bundled data. Restore data/p2pk_monthly.csv from this release.")
    return validate(OUT.read_bytes())


def mean_age(values, times):
    return fsum(x * t for x, t in zip(values, times)) / fsum(values)


def replay(weights, T, phase=0.5):
    """Match the fixed share to this particular profile, schedule and phase."""
    times = [i + phase for i in range(len(weights))]
    volume = fsum(weights)
    deposits = [x * t / (T + t) for x, t in zip(weights, times)]
    total = fsum(deposits)
    q = fsum(x * T / (T + t) for x, t in zip(weights, times)) / volume
    fixed = [x * (1 - q) for x in weights]
    assert isclose(fsum(fixed), total, rel_tol=1e-12)
    assert all(h <= f + 1e-10 * volume for h, f in zip(accumulate(deposits), accumulate(fixed)))
    age_h = mean_age(deposits, times)
    age_f = mean_age(fixed, times)
    assert isclose(age_h, age_f / (1 - q) - T, abs_tol=1e-10)
    return dict(T_months=T, phase=phase, volume_btc=volume, q=q, lifetime_deposit_btc=total,
                hyperbolic_24_btc=fsum(deposits[:24]), fixed_24_btc=fsum(fixed[:24]),
                hyperbolic_24_fraction=fsum(deposits[:24]) / total,
                fixed_24_fraction=fsum(fixed[:24]) / total,
                hyperbolic_month=age_h, fixed_month=age_f, lag_months=age_h - age_f)


def grid():
    w = monthly()
    profiles = {"historical": w, "uniform": [fsum(w) / len(w)] * len(w),
                "ascending": sorted(w), "descending": sorted(w, reverse=True)}
    for T in (12, 48):
        for phase in (0.0, 0.5, 1.0):
            for key, weights in profiles.items():
                yield dict(profile=key, **replay(weights, T, phase))


def main():
    total, count, panel = stocks()
    print(f"P2PK: {total} BTC in {count} outputs at height 978959. Separate panel: {panel}")
    w = monthly()
    print(f"Monthly median {median(w):.2f} BTC, top five share {fsum(sorted(w)[-5:])/fsum(w):.2%}")
    rows = list(grid())
    out = ROOT / "results" / "history.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f"{v:.14g}" if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
