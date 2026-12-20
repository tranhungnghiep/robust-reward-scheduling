"""Funding gaps, calibration, smooth limits and independent derivatives."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from funding_gap import check, A, coefficient
from solver_audit import evaluate, independent
from robust_pool import PowerPool

class GapTests(unittest.TestCase):
    def test_frontier_reconciliation(self):
        for first in [0,1]:
            for gamma in [.5,1.,2.]:
                row=check(np.full(48,1/12),gamma,'stock',first=first)
                pool=PowerPool([.05]*48,gamma=gamma,b=1/6)
                sample=(1+np.arange(48)*gamma/(6*(gamma+1)))**(-1/gamma)
                X,D=pool.simulate(sample)
                marks={48:X[-1]}
                if first: marks[1]=.05
                self.assertAlmostEqual(pool.solve(marks).deposits-D,row['gap'],12)
                self.assertAlmostEqual(row['slack']+row['convexity'],row['gap'],12)

    def test_two_dates_and_free_opening(self):
        for first in [0,1]:
            row=check([.1,.1],1,'stock',first=first)
            if first: self.assertAlmostEqual(row['gap'],0.,13)
            else: self.assertGreater(row['gap'],0.)

    def test_asymptotic_coefficients(self):
        for first in [0,1]:
            h=np.full(48*80,1/960)
            for mode,c in [('stock',coefficient(A)),('flat',.1*(.48-np.log(5)/5))]:
                row=check(h,1.,mode,first=first)
                self.assertAlmostEqual(row['gap_over_h']/c,1.,delta=.01)
            a=check(h,1.,'binding',first=first)
            b=check(np.full(48*40,1/480),1.,'binding',first=first)
            self.assertAlmostEqual(b['gap']/a['gap'],4.,delta=.08)
            self.assertAlmostEqual(a['slack'],0.,delta=2e-13)

    def test_calibration_mismatch(self):
        limit=A/(1+A)*(1-5**(-1-A))-(1-5**-A)*np.log(5)/4
        row=check(np.full(48*120,1/1440),1.,'stock',factor=0)
        self.assertAlmostEqual(row['gap'],limit,delta=.0002)

    def test_second_order_correction(self):
        a,b=[check(np.full(48*m,1/(12*m)),1.,'stock') for m in [24,48]]
        self.assertLess(a['corrected_gap'],a['gap'])
        self.assertAlmostEqual(a['corrected_gap']/b['corrected_gap'],4.,delta=.1)

    def test_constraint_derivatives(self):
        r=np.linspace(.9,.2,12)
        _,J,_,gradient=evaluate(r,.03,.2)
        for i,e in enumerate(np.eye(len(r))*1.e-6):
            a=evaluate(r+e,.03,.2)
            b=evaluate(r-e,.03,.2)
            np.testing.assert_allclose((a[0]-b[0])/2e-6,J[:,i],atol=1.e-9)
            self.assertAlmostEqual((a[2]-b[2])/2e-6,gradient[i],delta=1.e-9)

    def test_sqp(self):
        for fixed in [False,True]:
            marks={6:.22,12:.33}
            y=independent(.05,.12,.07,marks,fixed)[0]
            if fixed: marks[1]=.05
            opt=PowerPool([.05]*12,[.12]*12,b=.07).solve(marks)
            self.assertAlmostEqual(y,opt.deposits,delta=1.e-9)
