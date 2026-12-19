"""Matched paths isolate mechanics. No new camera data, control authority or qualification."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','tests','task','vision','learn','build')]
import phase4_matched_return as study
from phase4_matched_return import HOME,ROOT,SLOTS,read,sha


class MatchedReturn(unittest.TestCase):
    def test_identical_terminal_positions_and_elapsed_time(self):
        w = SimpleNamespace(start=np.tile(np.eye(3,4),(2,1,1)),u=np.array([.6,.8,0.]))
        w.start[1,:,3] = .012*w.u
        for target in (0,2,4):
            p,q = [study.poses(w,target,k) for k in study.PATHS]
            self.assertEqual(p.shape,q.shape)
            self.assertEqual(p.shape,(49,2,3,4))
            np.testing.assert_array_equal(p[:,:1],q[:,:1])
            np.testing.assert_array_equal(p[27-2*target:],q[27-2*target:])
            for poses,excursion in ((p,0.),(q,.25)):
                np.testing.assert_array_equal(poses[:,0],np.repeat(w.start[:1],49,axis=0))
                np.testing.assert_array_equal(poses[:,:,:,:3],np.repeat(w.start[None,:,:,:3],49,axis=0))
                right = 1000.*(poses[:,1,:,3]-w.start[1,:,3])@w.u
                self.assertAlmostEqual(right.max(),excursion)
                np.testing.assert_allclose(right[28:],-target*.05,atol=1.e-9)
                self.assertLessEqual(abs(np.diff(right)).max(),.050001)
        for t,k in ((True,'direct'),(-2,'direct'),(1,'reversed'),(4,'other')):
            with self.assertRaises(ValueError):
                study.steps(t,k)

    def test_paired_mechanics_receipts(self):
        f = HOME/study.ID
        cfg,lock,rows,r = [read(f/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(f/'start.json'),lock['start'])
        self.assertEqual(sha(f/'scores.json'),r['scores'])
        self.assertEqual(sha(f/'lock.json'),r['lock'])
        self.assertEqual(sha(HOME/study.SOURCE/'lock.json'),cfg['lock'])
        for name,pin in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(cfg['paths'],{str(t):{k:study.steps(t,k) for k in study.PATHS} for t in study.TARGETS})
        self.assertEqual(cfg['holds'],[0,4,20])
        self.assertEqual(cfg['unit_mm'],.05)
        self.assertEqual(list(rows),list(SLOTS))
        report = study.summarize(rows)
        self.assertEqual(report,{k:r[k] for k in report})
        self.assertEqual((r['traces'],r['unique_starts'],r['alarmed']),(24,3,0))
        self.assertLess(r['control']['error_mm'],1.e-6)
        self.assertEqual(r['control']['steps'],29)
        self.assertFalse(r['new_trials'] or r['authority'] or r['qualification'])
        for t,n in (('0',0),('2',4),('4',0)):
            for h in ('0','4','20'):
                q = r['pairs'][t][h]
                self.assertEqual((q['n'],q['flips'],q['loaded_flips']),(4,n,n))
                self.assertTrue(all(x>0 for x in q['delta_mm']))
        for key in ('missing','late','deep','drift','stale'):
            data = deepcopy(rows)
            profile = data[SLOTS[1]]['profiles']['2']['reversed']
            if key=='missing':
                del profile['samples']['20']
            elif key=='late':
                profile['alarms'] = ['tear']
            elif key=='deep':
                profile['min_deep'] = 1
            elif key=='drift':
                profile['max_slip_mm'] = .15
            else:
                profile['samples']['0']['change']['full']['action'] = 'in_band'
            with self.subTest(key=key),self.assertRaises(ValueError):
                study.summarize(data)
