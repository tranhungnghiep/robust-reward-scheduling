"""Check the example and the interpretation of the denominator in Table 2."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pooling_figure import example
from robust_pool import frontier_rows

class TestExample(unittest.TestCase):
    def test_merges(self):
        points=example()
        self.assertEqual([r['end'] for r in points],[24,24,48,48])
        self.assertGreater(points[0]['pooled'],points[2]['pooled'])
        for a,b in ((points[0],points[1]),(points[2],points[3])):
            self.assertLess(a['individual'],a['pooled'])
            self.assertLess(a['pooled'],b['individual'])
            self.assertGreater(a['x'],a['target'])
            self.assertAlmostEqual(b['x'],b['target'],12)
        for point in points[:-1]:
            self.assertLess(point['x_terminal_only'],point['target'])
        self.assertAlmostEqual(points[-1]['x_terminal_only'],.50,12)

    def test_retention(self):
        results=[r for r in frontier_rows() if r['calendar']=='H_terminal' and r['fixed_first']]
        self.assertEqual(len(results),6)
        self.assertEqual(len(set(r['H_D'] for r in results)),1)
        ratios=[r['H_D']/r['D'] for r in results if r['H_feasible']]
        self.assertEqual(len(ratios),5)
        self.assertEqual(ratios,sorted(ratios))
        self.assertTrue(all(0<z<=1 for z in ratios))
        self.assertAlmostEqual(ratios[3],.9792642332065583,12)
        self.assertFalse(results[-1]['H_feasible'])
