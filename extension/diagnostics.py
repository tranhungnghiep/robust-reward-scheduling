"""Checks independent of fitted blocks, including a direct three-date optimization."""
from fractions import Fraction as F
from math import log2
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq
from scipy.stats import binom
from sharp import D, envelope
from check import Day, pool


def counterexample():
    # All states are on the rising branch of M. Compare ordered shifts exactly.
    def evaluate(u, v):
        x = u/10
        y = v*(F(1,10) + x/5)
        assert x >= F(7,100) and x + y == F(112,675)
        assert 1/u - 1 <= 1/v - 1 - F(1,10)
        return x*u*(7-2*u)/5 + y*v*(7-2*v)/5
    pooled = evaluate(F(4,5), F(20,27))
    other = evaluate(F(81,100), F(11465,15687))
    assert pooled > other
    print("Ordered shifts (exact fractions)", float(pooled), float(other))


def band_cases():
    # Three dates, participation (u,h,w). Eliminate w using exact final volume.
    # Test a transfer from first to last for both extreme slopes on date two.
    a, h, b, floor = .2, .8, .2, .1
    m = 1-a*h
    for case, cap, minimum, x0, x2 in [
        ("depletion", .75, .1, .4, .2),
        ("feedback", .75, .1, .6, .48),
        ("deadline", .75, .58, .58, .22),
        ("plateau", .30, .1, .30, .1),
    ]:
        remaining = (1-a*x0)*(1-a*x2)
        Y = 1-m*remaining
        def w(u):
            return (1-remaining/(1-a*u))/a
        def slack(u):
            v = w(u)
            # Marginal extra cost when starting with a unit lead.
            return min(2*u + s*h*h - (1+s*h)*(2*v+b*v*v) for s in (-1,b))
        lo, hi = max(minimum, w(.6)), min(cap, w(floor))
        assert lo <= hi+1e-12
        # Slack increases with u. The upper endpoint is always allowed when
        # the cap blocks the start or the floor blocks the end of a transfer.
        if slack(lo) < 0:
            lo = brentq(slack,lo,hi,xtol=1e-15) if slack(hi)>0 else hi
        # Q/a = u^2 + (1-au) h^2 + m (1-au) w^2. Enumerate stationary points.
        t = Polynomial([0,1])
        z = 1-a*t
        numerator = z*(t*t+z*h*h) + m*((z-remaining)/a)**2
        roots = (numerator.deriv()*z+a*numerator).roots()
        cand = [lo,hi]+[r.real for r in roots if abs(r.imag)<1e-10 and lo<r.real<hi]
        def cost(u):
            return a*(u*u+(1-a*u)*(h*h+m*w(u)**2))
        direct = min(cand,key=cost)
        ds = [Day(l,r,1.,0.,b,a,0.) for l,r in [(0.,cap),(h,h),(floor,.6)]]
        fit, calls, blocks = pool(ds, {1:a*minimum,3:Y})
        q = cost(direct)
        err = max(abs(fit[0]-direct),abs(fit[1]-h),abs(fit[2]-w(direct)))
        q_fit = a*(fit[0]**2 + (1-a*fit[0])*(fit[1]**2 + m*fit[2]**2))
        qerr = abs(q_fit-q)
        assert err < 1e-11 and qerr < 1e-12
        if case in ("depletion","feedback"):
            assert abs(slack(direct))<1e-10
            assert (2*w(direct)+b*w(direct)**2<h)==(case=="depletion")
        if case=="deadline":
            assert abs(direct-minimum)<1e-12 and slack(direct)>0
        if case=="plateau":
            assert abs(direct-cap)<1e-12 and abs(w(direct)-floor)<1e-12
            assert slack(direct)<0  # nontrivial price interval for this profile
        yield dict(case=case,first_cap=cap,early_min=a*minimum,Y=Y,
                   u=direct,h=h,w=w(direct),Q=q,action_error=err,cost_error=qerr,
                   calls=calls,blocks=blocks)


def campaign(rows, cap_curve):
    core = {row['method']:row for row in rows if row['s']==row['actual_s']==.9}
    for name,row in core.items():
        r = np.array([row[f'r{i}'] for i in range(1,9)])
        probs = .9*r**log2(.9/.57)
        def total(ps):
            mass = np.array([1.])
            for p in ps:
                mass = np.convolve(mass,binom.pmf(np.arange(126),125,p))
            assert abs(sum(mass)-1)<1e-12
            return mass
        left,right = total(probs[:4]),total(probs[4:])
        early = sum(left[350:])
        joint = sum(left[k]*sum(right[570-k:]) for k in range(350,501))
        # Independent recursion over individual Bernoulli trials.
        mass = np.array([1.])
        for i,p in enumerate(probs):
            for _ in range(125):
                mass = np.r_[mass*(1-p),0.] + np.r_[0.,mass*p]
            if i==3:
                assert abs(sum(mass[350:])-early)<1e-12
                mass[:350] = 0.
        assert abs(sum(mass[570:])-joint)<1e-12
        result = dict(method=name,cost=row['cost'],early=early,joint=joint)
        if name=='shifted':
            # Mandatory first week removed, remaining blocks have lengths 3 and 4.
            g = (D(90)/D(57)).ln()/D(2).ln()
            lam = g/(10*(1+g))
            rho = D('.09')/(1-D('.456'))
            assert abs(float(g)-row['gamma'])<1e-14
            slope = np.diff(r[1:]**(-float(g)))
            assert list(np.flatnonzero(slope>float(lam)+1e-10))==[2]
            assert np.min(slope)>=float(lam)-1e-12
            ex = cap_curve(.1,float(g),4,float(rho))
            for d,e in enumerate(ex,1):
                assert abs(e-float(envelope(g,lam,rho,d))) < 1e-12
                result[f'E{d}']=e
            result.update(rho=float(rho),bound=1/(1+max(ex)),
                          retention=(5700-row['cost'])/(5700-core['exact']['cost']))
            assert result['bound']<=result['retention']<=1
        yield result



def response_stress(rows):
    """Replay unchanged nominal offers with different response shapes or scales."""
    from math import fsum
    for row in rows:
        if row["method"] not in ("exact", "shifted") or row["s"] != .9 or row["actual_s"] != .9:
            continue
        r = [float(row[f"r{i}"]) for i in range(1, 9)]
        assert r[0] == 1 and min(r[:4]) > .5 > max(r[4:]) and min(r) > 0
        base = log2(.90 / .57)
        for case, s, gamma in (("planned", .90, base),
                               ("fixed_eur5", .80, log2(.80/.57)),
                               ("uniform", .80, base)):
            # s multiplies opportunities. Only the normalized response enters
            # the free-date certificate. Week one is compulsory.
            p = [s * x**gamma for x in r]
            counts = [125 * x for x in p]
            radius = min((1 + gamma)*(x-y)/y**(1+gamma)
                         for x,y in zip(r[1:], r[2:]))
            if case == "uniform":
                assert abs(radius - row["planning_radius"]) < 1e-13
                assert abs(fsum(counts[:4]) - 350*8/9) < 1e-10
                assert abs(fsum(counts) - 570*8/9) < 1e-10
            if case == "fixed_eur5":
                assert radius < .1 and fsum(counts[4:]) > 220
            yield dict(method=row["method"], scenario=case, p5=s*.5**gamma,
                       p10=s, gamma=gamma, X4=fsum(counts[:4]),
                       late=fsum(counts[4:]), X8=fsum(counts), radius=radius)
