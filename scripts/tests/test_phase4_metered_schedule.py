"""Exercise both cadences including an independent fourth grant and fresh stationary checks."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_metered_bursts_audit as audit
from phase4_metered_bursts_audit import HOME,read,trial,task


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.at = task.bridge.optical.Instant(epoch=30,tick=414,stamp=20.7,sensor=99,
                                              closed=True,parked=True,closures=2)
        self.policy = task.confirmation.Recovery('a'*64,self.at)
        row = read(HOME/trial.previous.ID/'audit/scores.json')['probe_0_0']['observation']
        self.schedule = task.Schedule(row['allocation']['estimate'])
        self.motor = SimpleNamespace(events=[],failed=False)
        self.travel = (0.,0.)
        self.history = []
        self.robot = SimpleNamespace(w=SimpleNamespace(next_arm=0),physical=lambda:self.at)

    def act(self,i,e,dual='inward',digest=None):
        schedule = self.schedule
        self.at = replace(self.at,tick=self.at.tick+1,stamp=self.at.stamp+.05)
        d = 10.-(10.-e)
        label = 'would_pull' if d>.12 else 'in_band' if d>=-.12 else 'overstretch_veto'
        m = dict(usable=True,rows=[4,5,6],ref_mm=[10.]*3,cur_mm=[10.-e]*3,pair=[1,14],
                 e_out_mm=d,MAD_out_mm=0.,action=label)
        current = dict(facts=dict(pairs={'1-14':3}),measurement=m)
        event = dict(ids=['a'*64,digest or format(i,'064x')],reply=dict(current=current),timing=dict(ms=380.))
        view = dict(authority=False,uncertainty=dict(authority=False,labels=dict(combined=dual)),missing=4)
        gate = schedule.decide(self.policy,event,self.at,view,i)
        self.history.append(dict(decision=gate,view=view))
        def move(motor,travel,pair,now):
            self.assertEqual(now,self.at)
            self.assertTrue(all(0.<x<=.00005 for x in pair))
            motor.events.extend(pair)
            self.at = replace(now,tick=now.tick+2,epoch=now.epoch+1,stamp=now.stamp+.1)
            return tuple(x+y for x,y in zip(travel,pair,strict=True))
        if gate['reason']=='pull':
            with (patch.object(task.paired,'transaction',move),
                  patch.multiple(task.original,BEGIN=schedule.begin,segment=schedule.segment)):
                self.travel = task.Trial.bilateral_burst(self.robot,self.motor,self.travel,self.policy,
                                                        gate['verdict'],schedule.plan,i)
            schedule.used.append(gate['verdict'])
        expected = audit.expected(schedule.plan,self.history)
        np.testing.assert_allclose(np.array(expected)[:,1:]*.001,np.array(self.motor.events).reshape(-1,2),
                                   rtol=0.,atol=1.e-15)
        return gate['reason']

    def start(self,e=.12484):
        with task.base.fresh():
            for i,d in enumerate((1.5,.8,e)):
                self.assertEqual(self.act(i,d),'pull')

    def test_new_permission_and_confirmations(self):
        self.start()
        self.assertEqual((self.at.tick,self.at.epoch),(477,60))
        self.assertAlmostEqual(self.policy.travel,.0012+1.5*.12484*.001)
        self.assertEqual(self.act(3,.18),'pull')
        self.assertEqual((self.at.tick,self.at.epoch),(484,63))
        self.assertAlmostEqual(self.policy.travel,.0015)
        self.assertEqual(self.act(4,0.,'quiet'),'confirm')
        self.assertFalse(self.policy.done)
        self.assertEqual(self.act(5,0.,'quiet'),'confirm')
        self.assertTrue(self.policy.done)
        self.assertEqual(self.at.tick,486)
        self.assertEqual(len(self.motor.events),66)
        self.assertFalse(self.policy.timely)

    def test_full_request_preserved(self):
        self.start(.3)
        self.assertIsNone(self.schedule.short)
        self.assertEqual(self.at.tick,483)
        self.assertEqual(self.act(3,0.,'quiet'),'confirm')
        self.assertEqual(self.act(4,0.,'quiet'),'confirm')
        self.assertEqual(self.at.tick,485)
        self.assertTrue(self.policy.done)
        np.testing.assert_allclose(np.array(self.travel)*1000.,self.schedule.plan['moves']['independent'],
                                   rtol=0.,atol=1.e-12)

    def test_no_auto_spend(self):
        for e,state,digest,reason in ((.2,'unresolved',None,'dual_veto'),(.2,'inward',format(2,'064x'),
             'changed or reused frame'),(0.,'quiet',None,'no_pull'),(-.21,'quiet',None,
             'overstretch after active recovery')):
            with self.subTest(reason=reason):
                self.setUp()
                self.start()
                self.assertEqual(self.act(3,e,state,digest),reason)
                self.assertEqual(self.at.tick,478)
                self.assertEqual(len(self.motor.events),60)
                self.assertEqual(self.policy.updates,3)

    def test_no_fifth_or_passive_grant(self):
        self.start()
        self.assertEqual(self.act(3,.18),'pull')
        self.assertEqual(self.act(4,.18),'support budget exhausted')
        self.assertEqual(len(self.motor.events),66)
