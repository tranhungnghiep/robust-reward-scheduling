import sys
import unittest
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import radius as r

class RadiusTests(unittest.TestCase):
    def test_sharpness(self):
        for b in [.08,.12,r.RADIUS,.17,.2,.3]:
            base=r.witness(b,0.)
            for eps in [.0001,.15]:
                # perturbation slope less than minimum absolute hyperbolic slope
                self.assertLess(2*eps*math.pi**2/r.H**2,r.T/(r.T+r.H)**2)
                alt=r.witness(b,eps)
                self.assertAlmostEqual(alt['X48'],r.Y,places=12)
                self.assertLess(alt['ode_error'],1e-11)
                self.assertGreater(alt['X24'],base['X24'])
                if b<=r.RADIUS:
                    self.assertLess(alt['deposits'],base['deposits'])
                elif eps==.0001:
                    self.assertGreater(alt['deposits'],base['deposits'])
    def test_frontier(self):
        prev=1.
        for b in [0.,.08,.12,r.RADIUS,.20,.30,1.]:
            d=r.frontier(b)
            self.assertAlmostEqual(d['X48'],.5,places=11)
            self.assertLess(d['deposits'],prev)
            prev=d['deposits']
        self.assertAlmostEqual(r.frontier(r.RADIUS)['reciprocal_intercept'],1.)
        self.assertAlmostEqual(r.frontier(0)['deposits'],.5*(1-r.AREA/r.H))
    def test_intercept_and_clipping(self):
        for b in [0., .08, r.RADIUS, .30, 1.]:
            row = r.frontier(b)
            c = 2 * (row["reciprocal_intercept"] - 1)
            def share(t):
                w = max(0., c + b*t)
                return 1 / (1 + w/2)
            self.assertAlmostEqual(share(0), row["initial"])
            self.assertAlmostEqual(share(r.H), row["last"])
            total = r.quad(share, 0, r.H, points=[row["plateau"]])[0]
            self.assertAlmostEqual(total, r.AREA, places=10)
    def test_grid(self):
        for h in [1.,.25,1/30,1/4320]:
            d=r.grid(h)
            self.assertLessEqual(d['relative_error'],h/r.T)
            self.assertGreater(d['endpoint'],.2)
    def test_matched_endpoints(self):
        thresholds=[1/6,.1,2*math.log(5)/48]
        for (k,d),b in zip(r.growth([0.,24.,48.]),thresholds):
            self.assertAlmostEqual(k[0],0.)
            self.assertAlmostEqual(k[-1],4.)
            self.assertAlmostEqual(min(d),b)
