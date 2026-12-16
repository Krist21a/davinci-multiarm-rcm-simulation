"""A reused fixed-edge fit must never survive an exposure, including shared-memory reuse."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_narrow_datum as shared
from phase4_narrow_datum import window
import phase4_narrow_datum_replay as study
from phase4_narrow_datum_replay import read,sha


class NarrowFit(unittest.TestCase):
    def test_single_observation_ownership(self):
        shape = window.SHAPE
        planes = (np.zeros((*shape,3),np.uint8),np.zeros(shape,np.float32),np.zeros(shape,bool))
        for p in planes:
            p.flags.writeable = False
        rays = [window.Rays(a) for a in planes]
        with patch.object(shared.optics.wall,'datum',side_effect=[1,2]) as fit:
            one = shared.fitting(planes)
            self.assertEqual(one(*rays,20),1)
            self.assertEqual(one(*[window.Rays(a) for a in planes],20),1)
            self.assertEqual(fit.call_count,1)
            with self.assertRaises(shared.Unreadable):
                one(*rays,36)
            other = planes[1].copy()
            other.flags.writeable = False
            with self.assertRaises(shared.Unreadable):
                one(rays[0],window.Rays(other),rays[2],20)
            planes[0].flags.writeable = True
            with self.assertRaises(shared.Unreadable):
                one(*rays,20)
            planes[0][0,0,0] = 201
            planes[0].flags.writeable = False
            self.assertEqual(shared.fitting(planes)(*rays,20),2)
            self.assertEqual(fit.call_count,2)

    def test_unreadable_fits_not_reused(self):
        planes = tuple(np.zeros(window.SHAPE,np.float32) for _ in range(3))
        for p in planes:
            p.flags.writeable = False
        rays = [window.Rays(a) for a in planes]
        with patch.object(shared.optics.wall,'datum',side_effect=shared.Unreadable) as fit:
            once = shared.fitting(planes)
            for _ in range(2):
                with self.assertRaises(shared.Unreadable):
                    once(*rays,20)
            self.assertEqual(fit.call_count,2)

    def test_audit_complete(self):
        base = study.HOME/study.ID
        plan,lock,data,report = (read(base/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(plan['window'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['batches'],study.BATCHES)
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(sha(base/'start.json'),lock['start'])
        self.assertEqual(sha(base/'lock.json'),report['lock'])
        self.assertEqual(sha(base/'scores.json'),report['scores'])
        for k,v in study.summary(data).items():
            self.assertEqual(report[k],v,k)
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        self.assertEqual(report['window']['n'],164)
        self.assertEqual(report['window']['decisions'],read(study.BASE/'summary.json')['decisions'])
        for key,value in (('index',3),('ms',[0,14]),('ms',[3,201]),('reset',False)):
            changed = deepcopy(data)
            next(iter(changed['rows'].values()))[key] = value
            with self.assertRaises(ValueError):
                study.summary(changed)
        changed = deepcopy(data)
        changed['rows'].popitem()
        with self.assertRaises(ValueError):
            study.summary(changed)
        for k in ('equal','matched','bound'):
            changed = deepcopy(data)
            next(iter(changed['rows'].values()))[k] = False
            self.assertFalse(study.summary(changed)['passed'])
        self.assertEqual(sha(base/'summary.json'),'5fcccc685d8ff1459334a00e17ece1bf750a4aab9b6e624fc0178323600eaac1')
        self.assertTrue(report['passed'] and report['controls'])
        self.assertEqual(report['visits']['n'],31)
        for k in ('n','matched','equal','bound','faster'):
            self.assertEqual(report[k],195,k)
        self.assertEqual(report['decisions'],dict(UNCUT=52,BELOW=111,UNKNOWN=16,TARGET_CANDIDATE=16))
        for k in study.LABELS:
            self.assertEqual(report[k]['timely'],195)
        self.assertGreater(report['median_paired_ms'],0.)


if __name__=='__main__':
    unittest.main()
