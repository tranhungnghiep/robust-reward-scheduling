"""Numerical checks of Figure 1, interval loss and the dormant-stock example."""
from pathlib import Path
import sys
import unittest
from fractions import Fraction
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mechanism_figure import split,counts,PWLR_CAP


class Mechanism(unittest.TestCase):
    def test_one_share(self):
        ages=np.array([0.,.25,.5,1.,2.,3.,4.,9.])
        reward,deposit=split(ages)
        np.testing.assert_allclose(reward+deposit,1.)
        np.testing.assert_allclose(deposit/reward,ages)
        later=split(ages+1.)[0]
        np.testing.assert_allclose((reward-later)/reward,1/(2+ages))
        np.testing.assert_allclose(reward[[0,3,4,5,6]],[1,.5,1/3,.25,.2])

    def test_share_counts(self):
        for k in range(11):
            claim,reserve=counts(k)
            self.assertEqual((claim,reserve),(1,k))
            np.testing.assert_allclose([claim/(k+1),reserve/(k+1)],split(k))

    def test_pwlr_comparison(self):
        self.assertEqual(PWLR_CAP,.25)
        self.assertEqual(split(3)[0],PWLR_CAP)
        self.assertGreater(split(2.99)[0],PWLR_CAP)
        self.assertLess(split(3.01)[0],PWLR_CAP)
        self.assertAlmostEqual(split(10)[0],1/11)

    def test_dormant_stock_and_flow(self):
        lost=Fraction(9,10)
        finder=lost*Fraction(1,100)
        owner=(1-lost)*Fraction(1,10)
        self.assertEqual(finder/(finder+owner),Fraction(9,19))
        levy=Fraction(4,5)
        self.assertGreater(levy*owner,levy*finder)
