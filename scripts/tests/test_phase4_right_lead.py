"""Paired actuator and independent replay tests in synthetic coordinates."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import test_phase4_support_ramp as rig
import phase4_right_lead as lead
import phase4_right_lead_audit as audit
import run_phase4_right_lead_v1 as exp
import phase4_right_lead_pairing as review

RETURN = (.0015-8*.00015)/3


class RightLead(unittest.TestCase):
    def test_allocation(self):
        for step in (-.0003,.00005,.0001,RETURN,.00011,.00014,.00015):
            plan = lead.allocate(step)
            np.testing.assert_allclose(plan,audit.expected_steps(step),rtol=0.,atol=1.e-15)
            self.assertLessEqual(np.max(np.abs(plan)),.00005)
            np.testing.assert_allclose(np.sum(plan,axis=0),[step,step],atol=1.e-15,rtol=0.)
            np.testing.assert_allclose(np.sum(plan,axis=1),2.*np.asarray(lead.smooth.increments(step)))
            if step in (-.0003,.00005,.0001,.00015):
                self.assertTrue(all(a==b for a,b in plan))
        np.testing.assert_allclose(np.array(lead.allocate(RETURN))*60000,[[1,3],[2,2],[3,1]])
        for step in (float('nan'),-.0001,0.,.000151,True):
            with self.assertRaises(ValueError):
                lead.allocate(step)
            with self.assertRaises(ValueError):
                audit.expected_steps(step)

    def setUp(self):
        self.host = h = rig.SupportRamp()
        self.addCleanup(h.doCleanups)
        h.setUp()
        h.port.commands = 0
        h.port.physical = lambda:h.now
        h.port.data['recovery'] = {}
        self.snapshot = lambda:replace(h.now,epoch=h.port.commands)
        self.ramp = lead.Ramp(h.port,self.snapshot,h.send)
        self.history = [h.tcp.copy() for _ in range(353)]
        def advance(n):
            h.advance(n)
            self.history.extend(h.tcp.copy() for _ in range(n))
        h.world.steps = advance

    def sample(self):
        h = self.host
        h.now = replace(h.now,tick=h.now.tick+1,stamp=h.now.stamp+.05)
        self.history.append(h.tcp.copy())

    def prepare(self):
        self.ramp.relax(rig.CASE)
        for _ in range(2):
            self.sample()
            for _ in range(4):
                self.ramp.recover(.00015,self.snapshot())
        self.sample()
        self.assertEqual(self.host.now.tick,464)

    def record(self):
        self.prepare()
        for _ in range(3):
            self.ramp.recover(RETURN,self.snapshot())
        self.sample()
        h = self.host
        return dict(initial=h.origin,axis=h.world.u,steps=h.now.tick,epoch=h.now.epoch,
                    events=self.ramp.events,increments=self.ramp.motor.events,complete=True,failed=False)

    def test_every_pair(self):
        rec = self.record()
        verified = audit.movement(rec,np.stack(self.history),self.host.world.u)
        self.assertEqual((verified['verified_pairs'],verified['physical_pairs'],verified['leading_pairs']),(16,63,3))
        np.testing.assert_allclose(verified['actual_mm'],[0.,0.],atol=1.e-10)
        self.assertTrue(all(t['step_m']==s['step_m'] for t,s in
                            zip(rec['increments'][:108:2],rec['increments'][1:108:2],strict=True)))
        with self.assertRaises(ValueError):
            self.ramp.recover(.00001,self.snapshot())

    def test_bad_receipts_and_intermediate_pose(self):
        rec = self.record()
        tcp = np.stack(self.history)
        for key,value in (('accepted',False),('net_mm',0.),('step_m',RETURN/3.),('readback',False),
                          ('start',465),('q',[0.]*5)):
            fake = deepcopy(rec)
            fake['increments'][108][key] = value
            with self.assertRaises(ValueError):
                audit.movement(fake,tcp,self.host.world.u)
        for i in (464,465,476,481):
            fake = tcp.copy()
            fake[i,1,0,3] += .00002
            with self.assertRaises(ValueError):
                audit.movement(rec,fake,self.host.world.u)

    def test_refusal_and_no_retry(self):
        self.prepare()
        h = self.host
        h.refused = True
        with self.assertRaises(ValueError):
            self.ramp.recover(RETURN,self.snapshot())
        self.assertEqual(h.now.tick,464)
        self.assertTrue(self.ramp.failed and self.ramp.motor.failed)
        self.assertEqual([r['accepted'] for r in self.ramp.motor.events[-2:]],[True,False])
        self.assertTrue(all(not r['readback'] for r in self.ramp.events[-2:]))
        h.refused = False
        with self.assertRaises(ValueError):
            self.ramp.recover(RETURN,self.snapshot())
        self.assertAlmostEqual(self.ramp.recovered,.0012)

    def test_bad_ik(self):
        self.prepare()
        h = self.host
        h.solve.side_effect = [np.ones(6),np.full(6,np.nan)]
        before = len(h.sent)
        with self.assertRaises(ValueError):
            self.ramp.recover(RETURN,self.snapshot())
        self.assertEqual(len(h.sent),before)
        self.assertEqual(self.snapshot().tick,464)

    def test_no_injection(self):
        with self.assertRaises(ValueError):
            self.ramp.recover(RETURN,self.snapshot())
        self.assertFalse(self.host.sent)

    def test_stale(self):
        self.prepare()
        with self.assertRaises(ValueError):
            self.ramp.recover(RETURN,replace(self.snapshot(),epoch=0))
        self.assertEqual(self.host.now.tick,464)

    def test_readback_failure(self):
        self.prepare()
        self.host.shift = True
        with self.assertRaises(ValueError):
            self.ramp.recover(RETURN,self.snapshot())
        self.assertEqual(self.host.now.tick,466)
        self.assertTrue(self.ramp.failed and self.ramp.motor.failed)

    def test_registered_scores(self):
        folder = exp.HOME/exp.ID
        for k,pin in [('lock',exp.read(folder/'recovery/summary.json')['physical']),
                      ('dual/summary',review.DUAL),('effect/start',review.START)]:
            self.assertEqual(exp.sha(folder/(k+'.json')),pin)
        for k in ('recovery','dual','effect'):
            summary = exp.read(folder/k/'summary.json')
            self.assertEqual(summary['scores'],exp.sha(folder/k/'scores.json'))
            self.assertFalse(summary['qualification'])
        p = folder/'effect'
        rows = exp.read(p/'scores.json')
        data = exp.read(p/'summary.json')
        self.assertEqual(data,dict(review.study.summarize(rows),start=review.START,dual=review.DUAL,
            scores=exp.sha(p/'scores.json'),pairing=exp.sha(p/'pairing.json')))
        self.assertEqual((data['histories'],data['matched_images'],data['improved_histories']),(2,136,1))
        self.assertEqual((data['closures'],data['off_axis'],data['verified']),(8,0,0))
        self.assertEqual(rows['probe_3_0']['end'],500)
        self.assertFalse(rows['probe_3_0']['full'] or rows['probe_3_0']['forecast_contact'])
        f = deepcopy(rows)
        f['probe_3_0']['forecast_contact'] = True
        with self.assertRaises(ValueError):
            review.study.summarize(f)
        paired = exp.read(p/'pairing.json')
        self.assertTrue(all(all(x['functional'].values()) and not x['first']['matched']
                            and not x['first']['flags']['wide'] for x in paired['rows'].values()))

    def test_only_clocks_can_vary(self):
        def record(ms):
            d = dict(dual_evidence={})
            for i in range(3):
                key = 'recovery_'+str(i)
                timer = review.clock.assess(True,ms)
                d[key] = dict(consumed=True,event=dict(timing=timer),decision=dict(clock=timer,
                    all_timely_200_ms=ms<=200.,action='would_pull',requested_m=.0003))
                d['dual_evidence'][key] = dict(accepted=True,view=dict(ms=ms,reading=.29),elapsed_ms=ms*2)
            return d
        a,b = record(100.),record(260.)
        self.assertEqual(review.functional(a)[0],review.functional(b)[0])
        self.assertNotEqual(review.functional(a)[1],review.functional(b)[1])
        b['recovery_1']['decision']['requested_m'] = .0002
        self.assertNotEqual(review.functional(a)[0],review.functional(b)[0])
        b = record(100.)
        b['dual_evidence']['recovery_1']['accepted'] = False
        self.assertNotEqual(review.functional(a)[0],review.functional(b)[0])
        b['recovery_0']['decision']['all_timely_200_ms'] = False
        with self.assertRaises(ValueError):
            review.functional(b)

    def test_registered_controls(self):
        cfg = exp.read(exp.SPEC)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        self.assertEqual(cfg['controls'],[exp.control.ID]*4)
        self.assertEqual(cfg['physical'],exp.sha(exp.HOME/exp.control.ID/'lock.json'))
        self.assertFalse(cfg['qualification'] or cfg['independent_trials'])
        for name,pin in cfg['parents'].items():
            self.assertEqual(pin,exp.sha(exp.HOME/name/'summary.json'))
        for name,pin in zip(('recovery','dual'),cfg['scores'],strict=True):
            self.assertEqual(pin,exp.sha(exp.HOME/exp.control.ID/name/'summary.json'))


if __name__=='__main__':
    unittest.main()
