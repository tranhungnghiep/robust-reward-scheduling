"""Calibrated settlement comparisons for deterministic fluid models.

All time indices are month starts 0,...,47. Rates are per month. The 1,080
declared scenarios are separate from the denser grid used for illustration.
The scalar fitting variable is the month-2 share (also the constant share).
"""
from pathlib import Path
from itertools import product
from collections import Counter
import csv

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PS = (.0001, .0005, .001, .002, .005, .01, .02, .05)
QS = (0, .025, .05, .075, .10, .125, .15, .175, .20, .25, .30, .35, .40, .45, .50)
GAMMAS = (.5, 1., 2.)
TARGETS = (.25, .50, .75)
RULES = ('C', 'H', 'E')
N = 48


def fit(p, q, target, gamma, rho=1.):
    """Vectorized bisection at fixed target for each rule.

    Model 1 (rho=1) gives M=(p+qX)(1-X).
    Model 2 (q=0) gives M=p[(1-rho)(1-p)^i+rho(1-X)].
    Return full-reward ceiling and results (second share, X12, X48, D).
    NaN denotes a target unattainable under the family. All declared targets
    strictly exceed the amount settled by paying 100% in month 1 alone.
    """
    p, q, target, gamma, rho = np.broadcast_arrays(
        *[np.atleast_1d(np.asarray(x, float)) for x in (p, q, target, gamma, rho)])
    if (np.any((rho != 1) & (q != 0)) or np.any((rho < 0) | (rho > 1))
            or np.any((p <= 0) | (q < 0) | (p + q >= 1))
            or np.any((target <= p) | (target >= 1) | (gamma <= 0))):
        raise ValueError('Invalid parameters or target outside design range')
    ceiling = np.zeros_like(p)
    for _ in range(N):
        ceiling += (p + q * ceiling) * (1 - ceiling)
    ok = ceiling >= target
    a, b, y, g, renewal = (v[ok] for v in (p, q, target, gamma, rho))
    static = np.all(renewal == 1)
    power = g[0] if g.size and np.all(g == g[0]) else None

    def outcome(rule, v, record=False):
        x = np.zeros_like(v)
        if record:
            d = np.zeros_like(v)
        for i in range(N):
            if rule == 'C':
                r = v
            elif rule == 'H':
                r = v / (v + i * (1 - v)) if i else np.ones_like(v)
            else:
                r = v ** i
            if static:
                m = (a + b * x) * (1 - x)
            else:
                m = a * ((1 - renewal) * (1 - a)**i + renewal * (1 - x))
            u = r if power == 1 else np.sqrt(r) if power == .5 else (
                r*r if power == 2 else r**g)
            flow = m * u
            x += flow
            if record:
                d += flow * (1 - r)
                if i == 11:
                    first = x.copy()
        return (first, x, d) if record else x

    data = {}
    for rule in RULES:
        lo, hi = np.zeros_like(y), np.ones_like(y)
        for _ in range(53):
            mid = (lo + hi) / 2
            below = outcome(rule, mid) < y
            lo[below], hi[~below] = mid[below], mid[~below]
        v = (lo + hi) / 2
        first, x, d = outcome(rule, v, True)
        if np.any(abs(x - y) > 5e-12):
            raise ArithmeticError('Settlement mismatch')
        data[rule] = np.full(p.shape + (4,), np.nan)
        data[rule][ok] = np.column_stack([v, first, x, d])
    return ceiling, data


def experiment(rows):
    """One CSV row per scenario, preserving infeasible cases in the denominator."""
    ceiling, data = fit(*np.asarray(rows, float).T)
    out = []
    for k, (p, q, y, g, rho) in enumerate(rows):
        row = dict(p=p, q=q, target=y, gamma=g, rho=rho, ceiling=ceiling[k])
        for rule in RULES:
            for name, x in zip(('r1', 'X12', 'X48', 'D'), data[rule][k]):
                row[rule + '_' + name] = x if np.isfinite(x) else ''
        row['winner'], row['gap'] = 'infeasible', ''
        if ceiling[k] >= y:
            ranks = sorted((data[s][k, -1], s) for s in RULES)
            row['gap'] = ranks[-1][0] - ranks[-2][0]
            row['winner'] = ranks[-1][1] if row['gap'] > 1e-12 else 'tie'
        out.append(row)
    return out


def grid():
    return experiment(list(product(PS, QS, TARGETS, GAMMAS, (1.,))))


def persistent():
    return experiment([(.05, 0., .5, 1., rho) for rho in (0., .5, 1.)])


def write(name, rows):
    path = ROOT / 'results' / (name + '.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def figure():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from scipy.ndimage import distance_transform_edt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
    fig, axes = plt.subplots(1, 3, figsize=(7.12, 2.83), sharey=True)
    fig.subplots_adjust(top=.88, bottom=.295, left=.085, right=.989, wspace=.18)
    colors = ('#173F68', '#67C4B3', '#CB572C', '#ECEFF3')
    names = ('C   Constant', 'H   Hyperbolic', 'E   Exponential', 'Target infeasible')
    p, q = np.meshgrid(np.geomspace(min(PS), max(PS), 181), np.linspace(0, .50, 181))
    for ax, g, letter in zip(axes, GAMMAS, 'ABC'):
        ceiling, data = fit(p, q, .5, g)
        ds = np.stack([data[s][:, :, -1] for s in RULES])
        ax.set_facecolor(colors[-1])
        # Interpolate zero crossings of funding differences. Nearest-cell
        # extension only supplies values for contour interpolation at the
        # boundary. Cover the infeasible cells with a separate ceiling mask.
        near = tuple(distance_transform_edt(ceiling < .5, return_distances=False,
                                            return_indices=True))
        ax.set_facecolor(colors[0])
        for j in (1, 2):
            edge = ds[j] - np.maximum(ds[(j+1)%3], ds[(j+2)%3])
            ax.contourf(p, q, edge[near], levels=[0, 1], colors=[colors[j]])
        ax.contourf(p, q, ceiling, levels=[0, .5], colors=[colors[-1]])
        ax.contour(p, q, ceiling, levels=[.5], colors=['#667383'], linewidths=.6)
        ax.set(xscale='log', xlim=(p.min(), p.max()), ylim=(0, .5),
               xticks=[1e-4, 1e-3, 1e-2, .05], yticks=np.arange(0, .51, .1))
        ax.set_xticklabels([r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$','.05'])
        ax.minorticks_off()
        ax.tick_params(length=2.5, pad=2, labelsize=7.5, width=.6)
        ax.set_title(letter + r'   $\gamma = ' + f'{g:g}' + '$', loc='left',
                     fontsize=9, fontweight='bold', color=colors[0], pad=5)
        for side in ax.spines.values():
            side.set_linewidth(.5)
            side.set_color('#627287')
        for x, y, label, c in [(2.8e-4,.32,'E','white'),(.0026,.32,'H','#10324A'),
                               (.021,.32,'C','white'),(.00051,.051,'Infeasible','#41546A')]:
            ax.text(x,y,label,ha='center',va='center',fontsize=8 if len(label)>1 else 10,
                    fontweight='bold' if len(label)==1 else 'normal',color=c)
    axes[0].set_ylabel(r'Feedback coefficient $q$', labelpad=3)
    fig.text(.54,.154,r'Baseline opportunity rate $p$ (log scale)',ha='center',va='center')
    fig.legend(handles=[Patch(facecolor=c,label=s) for c,s in zip(colors,names)],
               loc='lower center', bbox_to_anchor=(.535, .005), ncol=4,
               frameon=False, fontsize=7.7, handlelength=1.25, columnspacing=1.8)
    path = ROOT / 'manuscript' / 'figures' / 'feedback.pdf'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight', pad_inches=.035, metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    scenarios = grid()
    write('feedback_grid', scenarios)
    write('feedback_persistent', persistent())
    print('Feedback grid:', Counter((s['gamma'], s['winner']) for s in scenarios))
    figure()
