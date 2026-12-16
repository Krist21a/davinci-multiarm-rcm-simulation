"""Bind each observation, interruption, intact challenge and the full accepted-pair history."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_confirm as study
from phase4_wide_confirm import read,sha


class FullConfirmation(unittest.TestCase):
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
        self.assertEqual(sha(folder/'summary.json'),'23eed07b73abe38e39c07553fb05bfdb6b9be9dcd480ff8f6d4b1863277c0f8c')
        self.assertEqual(plan['color'],list(study.COLOR))
        self.assertEqual(plan['phase'],'p11')
        self.assertTrue(report['passed'])
        self.assertEqual(report['reproduced'],4)
        self.assertEqual(report['total']['joint'],19)
        self.assertEqual(report['total']['references'],40)
        self.assertEqual(report['total']['intact'],20)
        self.assertEqual(report['total']['challenge'],dict(UNKNOWN=17,UNCUT=3))
        self.assertEqual(report['total']['late'],0)
        self.assertEqual(report['groups'][study.native.ID]['joint'],4)
        self.assertCountEqual(plan['controls'],plan['names'])
        for (g,n),(other,band) in zip(plan['names'],plan['controls'],strict=True):
            self.assertNotEqual(g,other)
            self.assertEqual(n,band)
        self.assertEqual(len(rows['/'.join(study.MISSING)]['observed']),1)

    def test_original_interlocks(self):
        rows = read(study.HOME/study.ID/'scores.json')
        for issue in ('latency','refused','uncut','selection','dropped','replacement','ref','interval'):
            altered = deepcopy(rows)
            key = next(iter(altered))
            pair = altered[key]
            post = pair['observed'][1]
            if issue=='latency':
                post['ms'] = 200.001
            elif issue=='refused':
                post['accepted'] = False
            elif issue=='uncut':
                pair['uncut'][1]['raw'] = 'TARGET_CERT'
            elif issue=='selection':
                post['mm'] += .001
            elif issue=='dropped':
                altered.pop(key)
            elif issue=='replacement':
                altered['/'.join(study.MISSING)]['observed'].append(post)
            elif issue=='ref':
                pair['observed'][0]['accepted'] = False
            else:
                post['interval'] = [3.1,3.5]
            with self.subTest(issue=issue):
                if issue in ('latency','refused','uncut','selection'):
                    self.assertFalse(study.summary(altered)['passed'])
                else:
                    with self.assertRaises(ValueError):
                        study.summary(altered)

    def test_adapter_is_scoped(self):
        previous = study.window.WORKER
        candidate = study.channel()
        self.assertEqual(candidate.__wrapped__.__globals__['W'],study.WORKER)
        self.assertEqual(study.window.WORKER,previous)
        self.assertNotEqual(study.WORKER,previous)
        rgb = np.arange(512*512*3,dtype=np.uint8).reshape(512,512,3)
        z = np.linspace(.01,.299,512*512,dtype=np.float32).reshape(512,512)
        for x,y in zip(study.response(rgb,z,study.REFERENCE),study.previous.compact(rgb,z,study.REFERENCE),strict=True):
            np.testing.assert_array_equal(x,y)
        c,d = study.response(rgb,z,study.SETTING)
        np.testing.assert_array_equal(c,np.rint(rgb*np.asarray(study.COLOR)).astype(np.uint8))
        np.testing.assert_array_equal(d,np.where(z<.20,z,np.float32(0.)))
        with self.assertRaises(ValueError):
            study.response(rgb,z,((.41,.41,.39),.20))


if __name__=='__main__':
    unittest.main()
