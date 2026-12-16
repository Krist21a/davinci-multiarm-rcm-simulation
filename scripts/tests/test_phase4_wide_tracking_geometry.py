"""Preserve every measured aperture veto and account for every numeric tracking error."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_tracking_geometry as study
from phase4_wide_tracking_geometry import read,sha,worker


class TrackingGeometry(unittest.TestCase):
    def test_sealed(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertFalse(report['authority'] or report['new_families'] or report['qualification'])
        self.assertEqual(sha(folder/'summary.json'),'d23b59b80df9f59ebb1cfae407e6684750716b0542ea06cf100da5f10bf496dd')
        self.assertEqual(report['references'],12)
        self.assertEqual(report['matched'],1296)
        for n,grid in rows.items():
            group = report['slots'][n]
            self.assertEqual(group['ambiguous'],0)
            self.assertEqual(group['reasons']['numeric'],group['estimates']['n'])
            self.assertEqual(group['reasons'][worker.VETO],group['aperture']['vetoes'])
            self.assertEqual(group['reference']['n'],group['estimates']['n'])
            self.assertEqual(sum(group['reasons'].values()),324)
        second = report['slots'][study.SLOTS[1]]
        self.assertEqual(second['estimates']['n'],145)
        self.assertGreater(second['estimates']['min'],3.)
        self.assertGreater(second['terms']['stations']['median'],1.40)
        self.assertLess(second['terms']['front']['median'],-1.08)
        for change in ('missing','component','veto','coverage'):
            bad = deepcopy(rows)
            grid = bad[study.SLOTS[1]]
            numeric = next(e for e in grid if 'parts' in e)
            refused = next(e for e in grid if e['reason']==worker.VETO)
            if change=='missing':
                grid.pop()
            elif change=='component':
                numeric['parts']['stations'] += .000001
            elif change=='veto':
                refused['aperture']['veto'] = 0
            else:
                numeric['covered'] = not numeric['covered']
            with self.subTest(change=change),self.assertRaises(ValueError):
                study.summary(bad)

    def test_aperture_exact(self):
        z = np.zeros((512,512),np.float32)
        z[4,5:9] = [.095,.104,.20,.13]
        g = dict(pixels=[[x,4] for x in range(5,9)],levels=[.101,.102],
                 returns=[.095,.104,0.,.13])
        result = study.aperture(g,z,.2)
        self.assertEqual(result['measured'],3)
        self.assertEqual(result['veto'],2)
        for name in ('repeat','substitute','erase','bounds'):
            r = deepcopy(g)
            if name=='repeat':
                r['pixels'][1] = r['pixels'][0]
            elif name=='substitute':
                r['returns'][2] = .2
            elif name=='erase':
                r['returns'][0] = 0.
            else:
                r['pixels'][1][0] = -1
            with self.subTest(name=name),self.assertRaises(ValueError):
                study.aperture(r,z,.2)

    def test_missing_station_is_not_an_estimate(self):
        before = dict(valid=[True,False,True,False,False,False])
        self.assertIsNone(study.reference_estimate(before,{},[2,4]))


if __name__=='__main__':
    unittest.main()
