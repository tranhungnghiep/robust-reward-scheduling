"""Independent constrained optimization, near ties and solve counts."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import minimize
from robust_pool import PowerPool

def evaluate(r,p,q):
    """End states, Jacobian and negative deposits with their gradient."""
    x=0.
    states=[]
    for t in r:
        x += (p+q*x)*(1-x)*t
        states.append(x)
    X=np.array(states)
    z=np.r_[0.,X[:-1]]
    a=np.cumprod(1+(q-p-2*q*z)*r)
    J=np.tril(np.outer(a,(p+q*z)*(1-z)/a))
    dx=X-z
    return X,J,-dx@(1-r),dx-np.r_[np.diff(r),1-r[-1]]@J

def independent(p,q,b,marks,fixed):
    """Enumerate possible lengths of a full prefix. No pooling or scalar fits."""
    n=max(marks)
    ix=np.array([i-1 for i in marks if i<n],dtype=int)
    y=marks[n]
    vals=np.array([marks[i+1] for i in ix])
    cap=evaluate(np.ones(n),p,q)[0]
    best=None
    attempts=0
    successes=0
    for k in range(int(fixed),1+int(np.sum(cap<=y+1e-13))):
        attempts+=1
        def ev(r):
            return evaluate(r,p,q)
        def inequalities(r):
            v=r[k+1:]
            return np.r_[r[k:-1]-v-b/2*v*v,ev(r)[0][ix]-vals]
        def jacobian(r):
            return np.vstack(((np.eye(n)-np.diag(1+b*r[1:],1))[k:-1],ev(r)[1][ix]))
        cons=[dict(type='eq',fun=lambda r:ev(r)[0][-1]-y,jac=lambda r:ev(r)[1][-1]),
              dict(type='ineq',fun=inequalities,jac=jacobian)]
        initial=.25 if q else (1-((1-y)/(1-p)**k)**(1/(n-k)))/p
        start=np.r_[np.ones(k),np.full(n-k,np.clip(initial,0.,1.))]
        res=minimize(lambda r:ev(r)[2], start, jac=lambda r:ev(r)[3],method='SLSQP',
                     constraints=cons,bounds=[(1,1)]*k+[(0,1)]*(n-k),
                     options=dict(ftol=1e-12,maxiter=150))
        err=max(abs(ev(res.x)[0][-1]-y),-inequalities(res.x).min(),
                -res.x.min(),res.x.max()-1, np.max(abs(1-res.x[:k]),initial=0.))
        if res.success and err<1e-9:
            successes+=1
            if best is None or -res.fun>best[0]:
                best=(-res.fun,err,k)
    assert best is not None
    return (*best,attempts,successes)

def compare():
    h=12/(12+np.arange(48))
    X=evaluate(h,.05,0.)[0]
    cases=[('H',True,{48:X[-1]}),('quarterly',True,{i:X[i-1] for i in range(3,49,3)}),
           ('terminal',False,{48:.5}),('annual',False,{12:.23,24:.36,36:.44,48:.50})]
    params=[(.05,0.,b) for b in [0.,.08,.12,1/6,59/348,.20]]
    params.extend((p,q,q-p) for p,q in [(.02,.12),(.01,.20),(.025,.15)])
    for p,q,b in params:
        for name,fixed,marks in cases[2 if q else 0:]:
            d,err,k,count,success=independent(p,q,b,marks,fixed)
            sol=PowerPool([p]*48,[q]*48,b=b).solve({**marks,1:p} if fixed else marks)
            diff=abs(d-sol.deposits)
            assert diff<1e-9
            yield dict(case=name,p=p,q=q,b=b,pool=sol.deposits,sqp=d,diff=diff,
                       violation=err,prefix=k,attempts=count,success=success)

def stress():
    pool=PowerPool([.05]*48,b=1/6)
    base=pool.solve({48:.5})
    cap=pool.simulate([1.]*48)[0][-1]
    for kind in ['tie','capacity']:
        for d in [-1e-7,-1e-11,-1e-14,0.,1e-14,1e-11,1e-7]:
            marks={48:cap+d} if kind=='capacity' else {24:base.path[24]+d,48:.5}
            try:
                z=pool.solve(marks)
                alt=pool.solve(marks,direct=True)
            except ValueError:
                assert kind=='capacity' and d>0
                yield dict(kind=kind,d=d,blocks=0,error=None,diff=None)
                continue
            error=max([abs(z.path[48]-marks[48])]+[v-z.path[i] for i,v in marks.items()])
            diff=abs(z.deposits-alt.deposits)
            assert max(error,diff)<1e-10
            yield dict(kind=kind,d=d,blocks=len(z.blocks),error=error,diff=diff)

def scaling():
    for n in [48,192,480,960,1920]:
        pool=PowerPool([1-.95**(48/n)]*n,b=8/n)
        X=pool.simulate(1/(1+4*np.arange(n)/n))[0]
        marks={i:X[i] for i in range(12,n+1,12)}
        a=pool.solve(marks)
        z=pool.solve(marks,direct=True) if n<=480 else None
        assert a.solves<=2*len(marks)-1
        if z: assert abs(z.deposits-a.deposits)<1e-9
        yield dict(n=n,K=len(marks),stack=a.solves,direct=z.solves if z else None)

if __name__=='__main__':
    for name,fn in [('solver',compare),('precision',stress),('scaling',scaling)]:
        data=list(fn())
        with (Path(__file__).resolve().parents[1]/'results'/('audit_'+name+'.csv')).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
            wr.writeheader()
            wr.writerows(data)
        print(name,len(data),data[-1])
