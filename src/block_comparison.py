"""Two target patterns at matched final volume. Count calls, not CPU time."""
from pathlib import Path
from robust_pool import PowerPool
import csv
import numpy as np

def run():
    for n in (48, 192, 480):
        pool = PowerPool([1-.95**(48/n)]*n, b=8/n)
        x = pool.simulate(1/(1+4*np.arange(n)/n))[0]
        full = {i: x[i] for i in range(12, n+1, 12)}
        terminal = pool.solve({n: x[n]})
        loose = {i: terminal.path[i]/2 if i < n else x[n] for i in full}
        for pattern, marks in [('binding', full), ('slack', loose)]:
            k = len(marks)
            s = pool.solve(marks)
            d = pool.solve(marks, direct=True)
            expected = k if pattern == 'binding' else 1
            assert len(s.blocks) == len(d.blocks) == expected
            assert s.solves == 2*k - expected
            assert d.solves == (k*(k+1)//2 if pattern == 'binding' else k)
            err = max(abs(x-y) for x,y in zip(s.path,d.path))
            gap = abs(s.deposits - d.deposits)
            for fit in (s,d):
                assert max(y-fit.path[i] for i,y in marks.items()) < 1e-9
                assert abs(fit.path[n]-marks[n]) < 1e-9
            assert max(err,gap)<1e-9
            yield dict(n=n,K=k,pattern=pattern,blocks=len(s.blocks),stack=s.solves,
                       scan=d.solves,max_path_error=err,deposit_error=gap)
if __name__ == '__main__':
    rows=list(run())
    with (Path(__file__).resolve().parents[1]/'results'/'block_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)

