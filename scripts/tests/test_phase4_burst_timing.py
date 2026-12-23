"""Simulated shutter and paired actuator receipts. No scene or physical data."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import run_phase4_optical_bursts_v2 as runner
from run_phase4_optical_bursts_v2 import task,bridge,HOME,read,sha
from phase4_burst_timing import original as old


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.data = read(HOME/'phase4_tooth_request_v1/scores.json')['rows']
        sample = self.data['probe_0_0']['initial']
        self.estimate = sample['visual']['estimate']
        self.row = sample['holds'][-1]
        self.start = bridge.optical.Instant(epoch=30,tick=414,stamp=414*.05,sensor=99,
                                            closed=True,parked=True,closures=2)
        self.policy = task.confirmation.Recovery(self.row['ids'][0],self.start)

    def gate(self,i,tick,wide='inward',quiet=False):
        at = replace(self.start,tick=tick,stamp=tick*.05,epoch=task.EPOCHS[i+1])
        m = self.row['transverse']
        if quiet:
            m = dict(m,cur_mm=m['ref_mm'],action='in_band',e_out_mm=0.,MAD_out_mm=0.)
        current = dict(facts=dict(pairs={'1-14':len(m['rows'])}),measurement=m)
        event = dict(ids=[self.row['ids'][0],format(tick,'064x')],reply=dict(current=current),timing=dict(ms=301.))
        view = dict(authority=False,uncertainty=dict(authority=False,labels=dict(combined=wide)),missing=4)
        v = task.decision(self.policy,event,at,view,self.estimate,i)
        if v['allowed'] and i<3:
            def waypoint(limit,now):
                return replace(now,epoch=now.epoch+1,tick=now.tick+6,stamp=now.stamp+.30)
            self.policy.execute(v['verdict'],task.clock(at),waypoint)
        return v['reason']

    def test_only_stationary_ticks_change(self):
        self.assertEqual(sha(runner.SPEC),runner.PIN)
        self.assertEqual(sha(runner.previous.SPEC),read(runner.SPEC)['previous_spec'])
        self.assertEqual(read(runner.SPEC)['ticks'],list(task.TICKS))
        self.assertIsNot(old.steps,task.steps)
        for row in self.data.values():
            plan = row['initial']['visual']['estimate']
            a,b = old.steps(plan),task.steps(plan)
            self.assertEqual([v for _,v in a],[v for _,v in b])
            self.assertEqual(a[:12],b[:12])
            for i,(j,k) in enumerate(zip(task.BEGIN[:-1],task.BEGIN[1:],strict=True)):
                self.assertEqual(b[j][0],task.TICKS[i+1])
                self.assertEqual(b[k-1][0]+3,task.TICKS[i+2])
        with task.fresh():
            self.assertIs(old.steps,task.steps)
        self.assertEqual(old.TICKS[2],439)

    def test_reject_shutter_at_completion(self):
        self.assertEqual(self.gate(0,415),'pull')
        self.assertEqual(self.policy.last.tick,439)
        self.assertEqual(self.gate(1,439),'stale or moving snapshot')
        self.assertTrue(self.policy.stopped)
        self.assertEqual(self.policy.updates,1)

    def test_fresh_and_confirm_twice(self):
        with task.fresh():
            for i,t in enumerate(task.TICKS[1:4]):
                self.assertEqual(self.gate(i,t),'pull')
                self.assertEqual(self.policy.last.tick+1,task.TICKS[i+2])
            self.assertAlmostEqual(self.policy.travel,.0015)
            self.assertEqual(self.gate(3,484,'quiet',True),'confirm')
            self.assertFalse(self.policy.done)
            self.assertEqual(self.gate(4,485,'quiet',True),'confirm')
            self.assertTrue(self.policy.done)
            self.assertFalse(self.policy.timely)

    def test_veto_or_insufficient_allowance(self):
        self.assertEqual(self.gate(0,415,'unknown'),'dual_veto')
        self.assertEqual(self.policy.updates,0)
        v = dict(transition='RECOVER_TENSION',action='would_pull',micro_m=[.00013]*4)
        self.assertIsNone(old.segment(self.estimate,0,v))
        self.assertIsNone(old.segment(self.estimate,0,dict(v,micro_m=[.00015]*3)))
        with self.assertRaisesRegex(ValueError,'partial physical waypoint'):
            task.clock(replace(self.start,epoch=31))
