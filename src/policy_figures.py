"""Figure 2 and additional scheduling diagnostics."""
from figures import *
import math


def axis(ax, x, y):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=2)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#9BAAB9")


def boundary():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.05, 2.35), gridspec_kw={"wspace": 0.34})
    t = np.linspace(0, 48, 481)
    a.set_title("A   Feedback tolerance along the path", pad=8)
    for z, c, ls, title in [
        (2 * np.log(5) / 48 * 5 ** (t / 48), rust, "--", "Exponential"),
        ((1 + t / 2) ** (-0.5) / 2, navy, ":", "Power"),
        (np.ones_like(t) / 6, teal, "-", "Hyperbolic"),
    ]:
        a.plot(t, z, color=c, ls=ls, label=title)
        i = np.argmin(z)
        if c != teal:
            a.plot(t[i], z[i], "o", ms=4, c=c, clip_on=False)
    a.set(xlim=(0, 48), ylim=(0, 0.53), xticks=np.arange(0, 49, 12))
    a.legend(loc="upper right", fontsize=7)
    axis(a, "Month after grace", "Local threshold per month")
    t = np.linspace(0, 12, 241)
    b.set_title("B   The same eight-month decline", pad=8)
    for g, c, ls in [(1, rust, "--"), (2, teal, "-"), (3, navy, ":")]:
        y = -math.expm1(-0.1 * (g + 8 * math.log(2) + 0.5 * (4 - g)))
        r = 1 / (1 + np.clip(t - g, 0, 8) / 8)
        b.plot(t, r, color=c, ls=ls, label=f"{100*y:.2f}%")
        b.scatter([g, g + 8], [1, 0.5], s=13, color=c, zorder=5)
    b.axvspan(0,2, fc=teal,alpha=.09,lw=0)
    b.axvspan(10,12,fc=teal,alpha=.09,lw=0)
    b.text(1,.66,"Full reward",rotation=90,ha="center",va="center",color=teal,fontsize=7.3)
    b.text(11,.72,"Floor period",rotation=90,ha="center",va="center",color=teal,fontsize=7.3)
    b.legend(loc="upper right",labelspacing=.24)
    b.set(xlim=(0, 12), ylim=(0.46, 1.04), xticks=range(0, 13, 2))
    axis(b, "Month", "Reward share")
    save(fig, "boundary")


def schedules():
    data = table("bands")
    fig, axes = plt.subplots(
        1, 2, figsize=(7.05, 2.22), sharey=True, gridspec_kw={"wspace": 0.09}
    )
    for ax, case, title in zip(
        axes,
        ["late", "event"],
        ["A   A minimum on the last three dates", "B   A fixed payment on date 10"],
    ):
        ax.set_title(title, pad=8)
        for kind, label, c, ls in [
            ("immediate", "Clipped hyperbola", rust, "--"),
            ("pool", "Robust optimum", teal, "-"),
        ]:
            row = next(r for r in data if r["case"] == case and r["method"] == kind)
            u = [float(row["u" + str(i)]) for i in range(1, 13)]
            ax.plot(
                range(1, 13),
                u,
                ls=ls,
                c=c,
                label=label,
                marker="o" if kind == "pool" else "s",
                markersize=3,
            )
        if case == "late":
            ax.fill_between([9.5, 12.3], 0.32, 0.65, color=navy, alpha=0.09)
            ax.text(10.95, 0.46, "Below\nfloor", color=navy, ha="center", fontsize=7)
            ax.legend(loc="lower left", fontsize=7)
        else:
            ax.scatter(10, 0.95, facecolors="none", edgecolors=navy, s=58, zorder=4)
            ax.text(
                9.3,
                0.95,
                "Required 95%",
                ha="right",
                va="center",
                fontsize=7,
                color=navy,
            )
        ax.set(xlim=(0.7, 12.3), ylim=(0.32, 1.045), xticks=[1, 3, 5, 7, 9, 10, 12])
        axis(ax, "Payment date", "Reward share" if case == "late" else "")
    save(fig, "policy")


if __name__ == "__main__":
    boundary()
    schedules()
