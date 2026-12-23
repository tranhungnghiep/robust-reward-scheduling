"""Fixed input weights and preassigned shifts, with no behavioral interpretation."""
import csv
from math import fsum,isclose
from history import monthly,ROOT

def plans():
    weights=monthly()
    for c in [-.5,0.,.5]:
        rewards=[1/(1+max(0,c+(i+.5)/12)) for i in range(len(weights))]
        B=0.
        D=[]; paid=[]
        for r,x in zip(rewards,weights):
            D.append((1-r)*x)
            paid.append(B/12)
            B+=D[-1]-paid[-1]
        assert isclose(B+fsum(paid),fsum(D),rel_tol=1e-12)
        yield [c,rewards[0],fsum(D[:24]),fsum(paid[:24]),fsum(D),B]
if __name__=='__main__':
    rows=list(plans())
    with (ROOT/'results'/'offsets.csv').open('w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['c','first_midpoint','deposits24','paid24','deposits96','balance96'])
        out.writerows(rows)
    assert all(x[3]<y[3] and x[4]<y[4] for x,y in zip(rows,rows[1:]))
