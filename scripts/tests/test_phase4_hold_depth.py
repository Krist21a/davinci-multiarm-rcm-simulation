"""Post-lock diagnostics retain all physical times, all four rows and all columns."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_depth as study
from phase4_hold_depth import HOME,ID,read,sha


class HoldDepthTest(unittest.TestCase):
    def test_missing_is_not_a_surface(self):
        sample = dict(residual_mm=[[None,-3.,-2.99,-40.]]*4,lifted=[0]*4)
        result = study.stats([sample])
        self.assertEqual([r['foreground'] for r in result.values()],[0,4,0,4])
        self.assertEqual(result['1']['invalid'],4)
        self.assertIsNone(result['1']['median_mm'])

    def test_archive(self):
        root = HOME/ID
        plan,rows,r = [read(root/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(root/'summary.json'),'622992ec8b611342cd526aa1a239e0bcb330363cfa984c4db969ec0be73d2c65')
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        for f,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/f),pin)
        self.assertEqual(r,dict(study.summarize(rows),start=sha(root/'start.json'),scores=sha(root/'scores.json')))
        self.assertEqual((r['frames'],r['sites']),(346,5536))
        self.assertFalse(r['qualification'] or r['authority'] or r['new_families'])
        near = r['near']
        self.assertEqual([near[n]['foreground'] for n in study.COLS],[23,0,0,828])
        self.assertEqual([near[n]['lifted'] for n in study.COLS],[828,0,0,0])
        self.assertTrue(all(v['invalid']==0 and v['sites']==828 for v in near.values()))
        bad = deepcopy(rows)
        bad[study.NAMES[0]]['near']['lifted'][2] = 3
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
