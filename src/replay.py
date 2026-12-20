"""Matched total deposits on fixed historical and counterfactual monthly flows."""
from math import fsum, isclose
from itertools import accumulate
import csv
from history import monthly, ROOT, mean_age


def compare(w, T, phase=.5, beta=1/12):
    t = [i+phase for i in range(len(w))]
    h = [T/(T+y) for y in t]
    budget = fsum(x*r for x, r in zip(w,h))
    q = budget/fsum(w)
    lo, hi = 0., 1.
    # z is monthly retention in the exponential rule.
    for _ in range(80):
        z = (lo+hi)/2
        if fsum(x*z**y for x,y in zip(w,t)) < budget:
            lo = z
        else:
            hi = z
    from math import log
    half = log(.5)/log(z)
    prev = None
    for name, shares, scale in [('constant',[q]*len(w),''),('hyperbolic',h,T),
                                ('exponential',[z**y for y in t],half)]:
        d = [x*(1-r) for x,r in zip(w,shares)]
        paid = []
        balance = 0.
        for v in d:
            paid.append(beta*balance)
            balance += v-paid[-1]
        assert isclose(fsum(d),fsum(w)-budget,rel_tol=1e-12)
        assert isclose(balance + fsum(paid),fsum(d),rel_tol=1e-12)
        if prev is not None:
            for left,right in zip(prev,(d,paid)):
                assert all(a+1e-8>=b for a,b in zip(accumulate(left),accumulate(right)))
        prev = d,paid
        yield dict(T=T,phase=phase,beta=beta,rule=name,half_months=scale,
                   total_btc=fsum(d),deposit24_btc=fsum(d[:24]),deposit24_frac=fsum(d[:24])/fsum(d),
                   paid24_btc=fsum(paid[:24]),paid24_frac=fsum(paid[:24])/fsum(d),
                   mean_date=mean_age(d,t),last_share=shares[-1])


def experiments():
    w=monthly()
    largest=set(sorted(range(len(w)),key=w.__getitem__)[-5:])
    for key,values in [('historical',w),('uniform',[fsum(w)/len(w)]*len(w)),
                       ('omit_top5',[0 if i in largest else x for i,x in enumerate(w)])]:
        for T in (12,48):
            for phase in (0.,.5,1.):
                for r in compare(values,T,phase):
                    yield dict(profile=key,**r)


if __name__=='__main__':
    rows=list(experiments())
    with (ROOT/'results'/'replay.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader()
        for r in rows:
            wr.writerow({k:f'{v:.12g}' if isinstance(v,float) else v for k,v in r.items()})
