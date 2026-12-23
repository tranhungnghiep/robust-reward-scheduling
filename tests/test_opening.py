"""Regression checks for the opening policy, independent of the fitted block solver."""
import csv
from math import log2
from pathlib import Path
import unittest


class OpeningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "extension" / "results"
        with (root / "phone_opening.csv").open() as f:
            cls.rows = {(r["opening"], r["method"]): r for r in csv.DictReader(f)}
        with (root / "phone.csv").open() as f:
            cls.original = {r["method"]: r for r in csv.DictReader(f)
                            if float(r["s"]) == float(r["actual_s"]) == .9}

    def test_design_and_certificates(self):
        self.assertEqual(len(self.rows), 4)
        g = log2(.90/.57)
        for (opening, method), record in self.rows.items():
            r = [float(record[f"r{i}"]) for i in range(1,9)]
            self.assertEqual(r[0] == 1., opening == "fixed")
            u = [x**g for x in r]
            self.assertAlmostEqual(sum(u[:4])*112.5, 350., places=8)
            self.assertAlmostEqual(sum(u)*112.5, 570., places=8)
            self.assertAlmostEqual(sum(x*y for x,y in zip(u,r))*1125,
                                   float(record["cost"]), places=8)
            self.assertLess(float(record["single_X4"]),350)
            for i in range(int(opening == "fixed"), 7):
                # Marginal-payment certificate from Corollary 2.
                gap = (1+1/g)*(r[i]-r[i+1]) - .1*u[i+1]*r[i+1]/g
                self.assertGreaterEqual(gap, -1.e-12)
                if i == 3:
                    self.assertGreater(gap, 0)
                elif method == "exact":
                    self.assertAlmostEqual(gap, 0., places=11)
                else:
                    self.assertAlmostEqual(1/u[i+1]-1/u[i], .1*g/(1+g), places=11)

    def test_matched_benchmarks(self):
        for method in ("exact", "shifted"):
            for key in ("cost", "X4", "X8", *(f"r{i}" for i in range(1,9))):
                self.assertAlmostEqual(float(self.rows["fixed", method][key]),
                                       float(self.original[method][key]), places=9)
        costs = {k: float(r["cost"]) for k,r in self.rows.items()}
        self.assertAlmostEqual(costs["fixed","exact"]-costs["free","exact"],124.41,places=2)
        self.assertAlmostEqual(costs["fixed","shifted"]-costs["fixed","exact"],.12,places=2)
        self.assertAlmostEqual(costs["free","shifted"]-costs["free","exact"],.43,places=2)

