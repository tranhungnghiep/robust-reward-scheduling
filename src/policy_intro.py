"""Draw the introductory policy comparison and the two benchmark panels.

python src/policy_intro.py --data DIR_WITH_DENSE_AND_MULTI_CSV --out manuscript/figures
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, TEAL, RUST, GREY = "#173F68", "#007B72", "#B5441D", "#495969"
GRID = "#DBE2E8"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9BAAB9", "axes.linewidth": .65,
    "axes.labelcolor": GREY, "text.color": NAVY, "pdf.fonttype": 42,
    "axes.axisbelow": True, "xtick.color": GREY, "ytick.color": GREY,
    "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 9.5,
})


def frame(fig, rect, title, subtitle):
    ax = fig.add_axes(rect)
    ax.grid(axis="y", lw=.6, color=GRID)
    ax.tick_params(length=2.3, width=.65, pad=3)
    ax.set_title(title, pad=17)
    ax.text(0, 1.045, subtitle, color=GREY, transform=ax.transAxes, va="bottom")
    return ax


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def share(x, c):
    """x is elapsed time in units T. The reciprocal slope is one in these units."""
    return 1 / (1 + np.maximum(0, x + c))


def introduction(path):
    fig = plt.figure(figsize=(7.05, 3.32))
    from matplotlib.patches import Rectangle
    row = fig.add_axes([.025,.71,.95,.28])
    row.set(xlim=(0, 5), ylim=(0, 1))
    row.axis("off")
    row.text(.01,.875,"One more share for the reserve every T",weight="bold",fontsize=9.8,va="center")
    for x0, label, col in [(3.39,"Claimant",NAVY),(4.22,"Reserve",TEAL)]:
        row.add_patch(Rectangle((x0,.812),.085,.126,fc=col))
        row.text(x0+.125,.875,label,fontsize=8.2,va="center")
    for k in range(5):
        start = k+.025
        w=.93/(k+1)
        v=share(k,0)
        assert np.isclose(v,1/(k+1))
        for j in range(k+1):
            row.add_patch(Rectangle((start+j*w,.321),w,.274,facecolor=NAVY if j==0 else TEAL,
                                    edgecolor="white",lw=1.1))
        date = ["0","T","2T","3T","4T"][k]
        frac = "1" if not k else "1/"+str(k+1)
        row.text(k+.49,.155,date+"   →   "+frac,ha="center",va="center",weight="bold",fontsize=8.3)
    fig.add_artist(plt.Line2D([.025,.975],[.691,.691],transform=fig.transFigure,color=GRID,lw=.85))

    axes = []
    for i, (title, sub) in enumerate([
        ("A   Basic", r"Start at the full reward"),
        ("B   Shifted", "Fit a terminal target"),
        ("C   Piecewise shifted", "Add a binding interim target"),
    ]):
        ax = frame(fig, [.084 + .316*i, .137, .265, .418], title, sub)
        ax.set(xlim=(0, 10), ylim=(0, 1.04), xticks=[0, 1, 2, 3, 5, 7, 10],
               yticks=[0, .25, .5, .75, 1])
        if i == 0:
            ax.set_yticklabels(["0", "25", "50", "75", "100"])
            ax.set_ylabel("Claimant share (%)")
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        axes.append(ax)
    fig.text(.533, .017, r"Time after grace, $t/T$", color=GREY,
             ha="center", fontsize=8.5)
    a, b, c = axes
    x = np.linspace(0, 10, 1001)
    a.plot(x, share(x, 0), c=NAVY)
    for k in (1, 2, 3, 10):
        v = 1 / (k + 1)
        a.plot(k, v, "o", ms=4.4, mfc=NAVY, mec="white", mew=.65,
               zorder=5, clip_on=False)
        a.annotate(f"1/{k+1}", (k, v), xytext=(5, 3) if k != 10 else (-2, 6),
                   textcoords="offset points", ha="left" if k != 10 else "right",
                   fontsize=8, fontweight="bold")
    a.text(.95, .83, r"$r = 1/(1+t/T)$", transform=a.transAxes, ha="right", fontsize=9)

    for offset, color, style, desc in [
        (-2, TEAL, "-", r"$c=-2$   Later decline"),
        (1, RUST, "--", r"$c=+1$   Lower start"),
    ]:
        b.plot(x, share(x, offset), c=color, ls=style, label=desc)
    b.legend(loc="upper right", bbox_to_anchor=(1.06, 1.0), frameon=False,
             handlelength=1.6, handletextpad=.5, labelspacing=.65,
             fontsize=7.5, labelcolor="linecolor")

    # Both blocks use absolute elapsed time. The mark is at t/T = 3.
    mark = 3
    c.axvline(mark, color="#92A2B1", lw=.85, ls=(0, (3, 3)))
    for segment, offset, color in [(x[x <= mark], -2, TEAL), (x[x >= mark], 1, RUST)]:
        c.plot(segment, share(segment, offset), color=color)
    v1, v2 = share(mark, -2), share(mark, 1)
    c.plot([mark]*2, [v1, v2], c=NAVY, lw=1.2)
    for v, color in [(v1, TEAL), (v2, RUST)]:
        c.plot(mark, v, "o", ms=4.6, mfc=color, mec="white", mew=.65, zorder=5)
    c.text(3.45, .89, "Milestone", fontweight="bold")
    c.text(3.45, .76, r"$c : -2 \to +1$", fontsize=8.5)
    c.text(3.5, .5, "50%", color=TEAL, va="center", fontweight="bold")
    c.text(3.5, .244, "20%", color=RUST, va="bottom", fontweight="bold",
           bbox=dict(facecolor="white", edgecolor="none", pad=.3))
    save(fig, path)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def evaluation(data, path):
    rows = sorted((r for r in read(data / "dense.csv")
                   if np.isclose(float(r["b"]), 1/6) and float(r["q"]) == 0),
                  key=lambda r: float(r["Y"]))
    target = np.array([100*float(r["Y"]) for r in rows])
    shifted = np.array([100*float(r["ret"]) for r in rows])
    basic = np.array([100*float(r["original"] or "nan") for r in rows])
    np.testing.assert_allclose(target, np.arange(10, 91))
    np.testing.assert_array_equal(np.isnan(basic), target >= 64)
    multi = read(data / "multi.csv")
    grids = [12, 24, 48, 96]
    cells = [[100*float(r["ret"]) for r in multi
              if int(r["n"]) == n and r["status"] == "ok"] for n in grids]
    if len(multi) != 864 or any(len(group) != 216 for group in cells):
        raise ValueError("The chart requires the complete 864-case grid.")

    fig = plt.figure(figsize=(7.05, 2.45))
    a = frame(fig, [.086, .206, .45, .607], "A   Refitting the terminal target",
              "48 dates, linear response, no diffusion")
    b = frame(fig, [.598, .206, .38, .607], "B   Shifted fits across grid sizes",
              "216 cases per grid, including controls")
    for ax in [a, b]:
        ax.set(ylim=(75, 103.7), yticks=range(75, 101, 5))
    a.set(ylabel="Funding retained (%)", xlabel="Terminal recovery target (%)",
          xticks=np.arange(10, 91, 10), xlim=(10, 90))
    a.axvspan(63.5, 90, color="#FBEEE9", zorder=-2)
    a.plot(target, shifted, color=TEAL)
    a.plot(target, basic, color=RUST, ls="--")
    a.plot(target[np.isfinite(basic)][-1], basic[np.isfinite(basic)][-1], "o", ms=4.3, mfc=RUST, mec="white", mew=.6)
    a.text(24, 96.3, "Shifted", color=TEAL, fontweight="bold", ha="center")
    a.text(40, 85.9, "Basic", color=RUST, fontweight="bold", ha="center")
    a.text(76.75, 86.5, "Basic fails\nrobustness", ha="center", va="center",
           color=RUST, linespacing=1.3)
    b.set(xlim=(-.45, 3.45), xticks=range(4), xticklabels=grids,
          xlabel="Number of dates")
    for values, color, symbol, pos in [
        (np.median(cells, axis=1), TEAL, "o", 5),
        (np.min(cells, axis=1), NAVY, "s", -10),
    ]:
        b.plot(range(4), values, color=color, marker=symbol, ms=4.7,
               mec="white", mew=.65, zorder=3)
        for i, y in enumerate(values):
            dx = 6 if i == 1 and pos < 0 else 0
            b.annotate(f"{y:.2f}", (i, y), xytext=(dx, pos), textcoords="offset points",
                       ha="center", fontsize=7.4, color=color)
    b.text(.08, 96.0, "Median", color=TEAL, fontweight="bold")
    b.text(1.65, 83.0, "Minimum", color=NAVY, fontweight="bold")
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    introduction(args.out / "Figure_1.pdf")
    evaluation(args.data, args.out / "Figure_4.pdf")
