"""Funding gap research checks. Python 3.10+, NumPy and SciPy.
No inputs from the paper or the pooling implementation. Outputs results/funding_gap.csv.
Time in units of T. Step = 1/(12*m), H = 4 unless otherwise specified.
"""
from math import log, expm1, log1p
from pathlib import Path
import csv
import random
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

A = -12*log(.95)
def coefficient(a):
    return a*(2+a)*quad(lambda z:z**(-3-a)*(log(z)-(z-1)*log(5)/4),1,5)[0]

def check(widths,gamma,mode,first=1,factor=1.,rates=None):
    h=np.asarray(widths)
    # Opportunity bound b[i] is attached to the jump from i-1 to i.
    t=np.r_[0.,h[1:].cumsum()]
    n=len(h)
    b=2*h*factor
    bar=(1+2*gamma*t/(gamma+1))**(-1/gamma)
    if mode=='stock':
        p=-np.expm1(-A*h)
        q=np.zeros(n)
    elif mode=='flat':
        p=.1*h
    elif mode=='binding':
        p=h/24
    elif mode=='diffusion':
        p=.08*h; q=.45*h
    elif mode=='random':
        p,q=rates
    else: raise ValueError(mode)
    def sim(r):
        u=r**gamma
        if mode=='stock':
            S=np.r_[1.,np.cumprod(1-p*u)]
            M=S[:-1]*p
        elif mode=='flat':
            # Taper beyond x=.6, never reached on the matched paths.
            M=p
        elif mode=='binding':
            # Affine up to x=.6. During shooting only terminal comparisons
            # matter beyond .6, so the same affine law may be continued there.
            M=p*np.r_[1.,np.cumprod(1+2*h[:-1]*u[:-1])]
        else:
            x=0.; M=np.empty(n)
            for i in range(n):
                M[i]=(p[i]+q[i]*x)*(1-x)
                x+=u[i]*M[i]
        dx=u*M
        return np.r_[0.,np.cumsum(dx)],M,dx@(1-r)
    X,m,D=sim(bar)
    if mode in ('binding','flat'):assert X[-1]<.6
    def profile(v):
        r=np.ones(n)
        for i in range(n-1,first-1,-1):
            if v>=1:break
            r[i]=v
            v+=b[i]*v**(gamma+1)/(gamma+1)
        return r
    def fit(fun,lo,hi):
        return fun(brentq(lambda v:sim(fun(v))[0][-1]-X[-1],lo,hi,xtol=2e-18,rtol=1.e-15))
    opt=fit(profile,0.,1.)
    Y,mo,Do=sim(opt)
    err=abs(X[-1]-Y[-1])
    assert err<1e-10
    def robust(r):
        return np.min(r[:-1]-np.minimum(1.,r[1:]+b[1:]*r[1:]**(gamma+1)/(gamma+1)))
    assert min(robust(bar),robust(opt))>-1e-12
    delta=X-Y
    assert min(delta)>-1e-10
    assert Do>=D-1.e-11
    u=bar**gamma; v=opt**gamma
    R=u*bar-v*opt-(1+1/gamma)*opt*(u-v)
    split=((b*delta[:-1]-(m-mo))@(opt**(gamma+1)/gamma),m@R)
    assert min(split)>-1e-10
    assert abs(sum(split)-(Do-D))<2e-10
    if factor<=1:
        w=(1+1/gamma)*(opt**(-gamma)-1)
        E=sum(2*h[first+1:]-np.log1p(b[first+1:]))
        assert max(abs(w[first:]-2*t[first:]))<=E+1e-9
        B=sum(2*h[1:])
        C=(1+gamma*B/(gamma+1))/(gamma+1)
        assert Do-D<=X[-1]*C*E+1e-10
    ans=dict(mode=mode,gamma=gamma,n=n,first=first,factor=factor,h=max(h),target=X[-1],gap=Do-D,
             gap_over_h=(Do-D)/max(h),gap_over_h2=(Do-D)/max(h)**2,slack=split[0],
             convexity=split[1],terminal_error=err,corrected_gap=None)
    if gamma==factor==1 and np.all(h==h[0]):
        l=h[0]
        def corrected(c):
            y=1+c+t-l*np.log1p(t/(1+c+2*l))
            y[:first]=1.
            return 1/y
        # At rounding equality an exact zero intercept is allowed.
        r=corrected(0.)
        if sim(r)[0][-1]>X[-1]+1e-15:r=fit(corrected,0.,2.)
        xc,_,dc=sim(r)
        assert robust(r)>-1e-12 and abs(xc[-1]-X[-1])<1e-10 and dc<=Do+1.e-10
        ans['corrected_gap']=Do-dc
    return ans

def main():
    rows=[]
    for mode,gamma in [('stock',1),('binding',1),('flat',1),('diffusion',1),('stock',.5),('stock',2)]:
        for m in [1,2,4,12,30,60,120,240,480]:
            rows.append(check(np.full(48*m,1/(12*m)),gamma,mode))
    for m in [1,12,120,480]:
        for factor in [0.,.72]:
            rows.append(check(np.full(48*m,1/(12*m)),1.,'stock',factor=factor))
    rng=random.Random(761)
    for k in range(500):
        n=rng.randrange(4,85)
        h=np.array([rng.uniform(.2,1.8) for _ in range(n)])
        h*=rng.uniform(.15,3.5)/h.sum()
        p=np.array([rng.uniform(.001,.2) for _ in h])
        q=np.array([rng.uniform(0,min(.94-a,a+2*s)) for a,s in zip(p,h)])
        rows.append(check(h,rng.choice([.5,1,2]),'random',k%2,rates=(p,q)))
    with open(Path(__file__).resolve().parents[1]/'results/funding_gap.csv','w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print('Cases',len(rows),'max terminal error',max(r['terminal_error'] for r in rows))
    print('Stock coefficient (gap per h/T)',coefficient(A),'pp per month',100*coefficient(A)/12)
    print('Flat coefficient',.1*((1-1/25)/2-log(5)/5))
if __name__=='__main__':main()
