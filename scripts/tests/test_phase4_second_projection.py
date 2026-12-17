"""Distinguish eighth-frame alignment from a ninth uncut return, and count real side damage."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_sweep as study
from phase4_second_sweep import read,sha,HOME,ID,SLOTS


class SecondProjection(unittest.TestCase):
    def test_park_occurs_after_the_bite(self):
        data = read(study.BASE/'continuation/scores.json')
        self.assertEqual([study.rechecked(item) for item in data.values()],[True,True,False,False])
        for path in (('hold','next_confirm','verified'),('parked','park','passed'),
                     ('second','passed'),('aligned',),('continuation','confirmed')):
            row = deepcopy(data[SLOTS[0]])
            p = row
            for k in path[:-1]:
                p = p[k]
            p[path[-1]] = False
            self.assertFalse(study.rechecked(row))
        row['confirmed'] = True
        with self.assertRaises(ValueError):
            study.rechecked(row)

    def test_collateral_rejections(self):
        folder = HOME/ID
        plan,lock,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'0d279c69cb98e23d8c5e297b3c1a4f72dac71650c4d11c16c11a46720b2e7eac')
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        self.assertEqual(report,dict(study.summarize(rows),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
        for file,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual([report[k] for k in ('closed_approach','projections','exact','joint','precise_pairs')],
                         [2,4,0,0,1])
        self.assertFalse(report['actual_second_bites'] or report['authority'] or report['qualification'])
        for v in rows.values():
            for event in v['projected']:
                self.assertEqual(event['prefix'],5)
                self.assertTrue(event['off_centre'])
                self.assertGreater(event['travel_mm'],2.)
                self.assertFalse(event['passed'])
        rows[SLOTS[0]]['projected'][0]['passed'] = True
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
