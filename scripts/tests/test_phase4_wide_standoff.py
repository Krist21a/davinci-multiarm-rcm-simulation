"""Every in-range depth, failed reference and rejected post-bite observation stays in the record."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_standoff as study
from phase4_wide_standoff import read,sha


class RangeResponse(unittest.TestCase):
    def test_global_range_does_not_mask_the_front(self):
        im = np.resize(np.arange(256,dtype=np.uint8),(960,1280,3))
        z = np.resize(np.array([0.,.1,.120,.13,.14999,.15,.18,.199,.2,.28],dtype=np.float32),im.shape[:2])
        first = z.copy()
        color,raw = study.optics(im,z,(.60,.30))
        np.testing.assert_array_equal(color,study.bind.response.mapped(im))
        self.assertIs(raw,z)
        for far in (.15,.18,.20):
            color,d = study.optics(im,z,(.43,far))
            np.testing.assert_array_equal(color,np.rint(im.astype(float)*.43).astype(np.uint8))
            np.testing.assert_array_equal(d[z<far],z[z<far])
            self.assertFalse(d[z>=far].any())
        np.testing.assert_array_equal(z,first)
        for bad in (z-.2,z*0.,z+np.nan,z+.19,z.astype(float)):
            with self.assertRaises(ValueError):
                study.optics(im,bad,(.60,.30))
        with self.assertRaises(ValueError):
            study.optics(im,z,(.60,.14))

    def test_full_grid_and_vetoes(self):
        path = study.HOME/study.ID
        plan,lock,report,rows = (read(path/(k+'.json')) for k in ('start','lock','summary','scores'))
        self.assertEqual(sha(path/'start.json'),lock['start'])
        self.assertEqual(sha(path/'lock.json'),report['lock'])
        self.assertEqual(sha(path/'scores.json'),report['scores'])
        self.assertEqual(plan['study'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['settings'],[list(s) for s in study.SETTINGS])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertFalse(report['new_families'] or report['qualification'] or report['authority'])
        self.assertEqual(report['metrics'][0]['matched'],23)
        self.assertEqual(report['slots'],12)
        self.assertEqual(report['missing'],1)
        for mutate in ('missing','extra','resumed','mutated'):
            data = deepcopy(rows)
            slots = data[0]['paths']
            if mutate=='missing':
                slots.popitem()
            elif mutate=='extra':
                slots['/'.join(study.MISSING)]['second'] = {}
            elif mutate=='resumed':
                next(iter(slots.values()))['pair']['accepted'] = False
            else:
                next(iter(slots.values()))['pair']['matched'] = False
            with self.assertRaises(ValueError):
                study.summary(data)
        self.assertEqual(sha(path/'summary.json'),
                         '5e10823386ae36bb371279d12a957074e8f35ed91c0fbc3ba056e811ba4cfd3b')
        self.assertEqual(report['calls'],370)
        self.assertEqual(report['post'],82)
        self.assertEqual(report['eligible'],[])
        self.assertEqual(report['late'],0)
        accepted = [(name,x['second']) for row in rows for name,x in row['paths'].items()
                    if x.get('second',{}).get('accepted')]
        self.assertEqual(len(accepted),19)
        self.assertTrue(all(name.endswith('/probe_1_0') for name,_ in accepted))
        self.assertEqual(sum(e['accurate'] for _,e in accepted),2)
        for _,e in accepted:
            self.assertTrue(e['below'])
            self.assertLessEqual(abs(e['mm']-3.),.80)
            self.assertEqual(e['accurate'],e['interval'][0]<=3.<=e['interval'][1])


if __name__=='__main__':
    unittest.main()
