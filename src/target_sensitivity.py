"""Refit a full-opening hyperbola to externally specified volumes (Table 3)."""
import math
from scipy.optimize import brentq

from robust_pool import PowerPool, export
from solver_audit import independent

N = 48
P = .05
B = 1/6
LAWS = (0., .10, .15)
TARGETS = (.25, .50, .75)


def rewards(t):
    return [1.] + [t/(t+i) for i in range(1, N)]


def threshold(t):
    return 2*(t+N-1)/(t*(t+N-2))


def prefix_ceiling(k):
    """Supremal depletion volume with exactly k full rewards, 1 <= k < N."""
    if not 1 <= k < N:
        raise ValueError("Expected a full opening followed by a nonempty tail")
    # The first nonfull reward tends to 1 from below. Invert the binding
    # constraint only from the following period, avoiding cancellation.
    w = [1.] * (k+1)
    while len(w) < N:
        w.append(2*w[-1]/(1+math.sqrt(1+2*B*w[-1])))
    return 1-math.prod(1-P*r for r in w)


def compare(q, target):
    pool = PowerPool([P]*N, [q]*N, b=B)
    def volume(t):
        return pool.simulate(rewards(t))[0][-1]

    # Increasing T raises volume and lowers the sharp grid threshold.
    t_max = brentq(lambda t: threshold(t)-B, .01, 100.)
    y_max = volume(t_max)
    t = brentq(lambda t: volume(t)-target, 0., 1e4, xtol=1e-14)
    h = rewards(t)
    path, deposits = pool.simulate(h)
    radius = threshold(t)
    direct = min(2*(h[i-1]-h[i])/h[i]**2 for i in range(2, N))
    assert abs(direct-radius) < 1e-11
    assert abs(path[-1]-target) < 1e-12
    feasible = radius >= B-1e-12
    assert feasible == (target <= y_max+1e-12)
    optimum = pool.solve({1: P, N: target})
    assert abs(optimum.path[-1]-target) < 1e-12
    assert abs(optimum.rewards[0]-1) < 1e-12
    if feasible:
        assert deposits <= optimum.deposits+1e-12
    return dict(p=P, q=q, b=B, Y=target, T=t, radius=radius,
                T_max=t_max, Y_max=y_max, D_H=deposits, D_star=optimum.deposits,
                r1_H=h[1], r1_star=optimum.rewards[1],
                full_periods=sum(r == 1. for r in optimum.rewards),
                feasible=int(feasible), retention=deposits/optimum.deposits if feasible else None)


def checked_rows():
    for q in LAWS:
        for target in TARGETS:
            row = compare(q, target)
            # Independent direct optimization over 48 rewards with a full opening.
            d, err, k, attempts, success = independent(P, q, B, {N: target}, True)
            diff = abs(d-row['D_star'])
            assert diff < 1e-9 and err < 1e-9
            yield dict(**row, sqp=d, diff=diff, violation=err, prefix=k,
                       attempts=attempts, success=success)


if __name__ == '__main__':
    data = list(checked_rows())
    export('target_sensitivity', data)
    export('prefix_ceilings', [dict(k=k, Y_sup=prefix_ceiling(k)) for k in range(1, N)])
    print('External targets:', len(data), 'max deposit discrepancy', max(r['diff'] for r in data))
