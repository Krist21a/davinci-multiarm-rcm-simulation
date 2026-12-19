"""Exercise timed optical grants, bilateral motion and independent rejection of changed records."""
from copy import deepcopy
from dataclasses import asdict,replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import test_phase4_right_lead as prior
import phase4_right_reserve as controller
import phase4_right_reserve_audit as audit
import run_phase4_right_reserve_v3 as exp
from unittest.mock import patch

STEP = prior.RETURN


class Reserve(unittest.TestCase):
    sample,prepare = prior.RightLead.sample,prior.RightLead.prepare

    def setUp(self):
        prior.RightLead.setUp(self)
        h = self.host
        self.ramp = exp.Ramp(h.port,self.snapshot,h.send)
        self.prepare()
        state = asdict(self.snapshot())
        d = self.data = h.port.data
        d['recovery']['observed'] = ['recovery_0','recovery_1','recovery_2']
        d['dual_evidence'] = dict(recovery_2=dict(tick=464,accepted=True,wide='paired'))
        d['paired'] = dict(hd='recovery_2',paired_digest='hd',digest='wide')
        d['recovery_2'] = dict(consumed=True,steps=464,before=state,after=state,digest='hd',
            decision=dict(digest='primary',transition='RECOVER_TENSION',action='would_pull',
                          micro_m=[STEP]*3,requested_m=3*STEP),
            event=dict(ids=['loaded','primary'],reply=dict(current=dict(transverse=dict(ids=['origin','hd'])))))

    def finish(self):
        for _ in range(3):
            self.ramp.recover(STEP,self.snapshot())
        self.sample()
        self.sample()
        h = self.host
        return dict(self.data['recovery'],initial=h.origin,axis=h.world.u,steps=h.now.tick,epoch=h.now.epoch,
                    events=self.ramp.events,complete=True,failed=False)

    def test_substantial_ledger_difference_still_refused(self):
        self.ramp.motor.total += 1.e-9
        with self.assertRaises(ValueError):
            self.ramp.recover(STEP,self.snapshot())
        self.assertEqual(self.host.now.tick,464)

    def test_actual_travel_and_no_fourth_command(self):
        rec = self.finish()
        r = self.ramp
        result = audit.movement(rec,np.stack(self.history),self.host.world.u)
        np.testing.assert_allclose(result['applied_mm'],[1.5,1.4],atol=1.e-12)
        np.testing.assert_allclose(result['actual_mm'],[0.,-.1],atol=1.e-12)
        self.assertEqual((result['verified_pairs'],result['physical_pairs']),(16,63))
        controller.final_readback(r.initial,r.u,r.total,self.host.tcp)
        with self.assertRaises(ValueError):
            controller.final_readback(r.initial,r.u,(0.,0.),self.host.origin)
        with self.assertRaises(ValueError):
            r.recover(.00001,self.snapshot())

    def test_stale_refused_or_wrong_camera(self):
        for path,key,value in [('paired','paired_digest','other'),('recovery_2','consumed',False),
                               ('dual_evidence.recovery_2','accepted',False),('dual_evidence.recovery_2','tick',463),
                               ('recovery_2.decision','micro_m',[STEP]*2),('recovery_2.decision','action','missing'),
                               ('recovery_2.decision','digest','new')]:
            d = deepcopy(self.data)
            row = d
            for k in path.split('.'):
                row = row[k]
            row[key] = value
            with self.assertRaises(ValueError):
                controller.grant(d,self.snapshot(),STEP)
        with self.assertRaises(ValueError):
            self.ramp.recover(STEP,replace(self.snapshot(),parked=False))
        self.assertEqual(self.host.now.tick,464)

    def test_no_retry_after_refusal(self):
        self.host.refused = True
        with self.assertRaises(ValueError):
            self.ramp.recover(STEP,self.snapshot())
        self.host.refused = False
        with self.assertRaises(ValueError):
            self.ramp.recover(STEP,self.snapshot())
        self.assertEqual(self.host.now.tick,464)
        self.assertTrue(self.ramp.failed and self.ramp.motor.failed)

    def test_independent_audit_catches_hidden_motion(self):
        rec = self.finish()
        tcp = np.stack(self.history)
        for key,i,field,value in [('increments',109,'step_m',STEP/3),('events',27,'applied_m',STEP),
                                   ('events',29,'readback',False),('increments',110,'closed',False)]:
            altered = deepcopy(rec)
            altered[key][i][field] = value
            with self.assertRaises(ValueError):
                audit.movement(altered,tcp,self.host.world.u)
        bad = deepcopy(rec)
        bad['reserve']['applied_m'][1] = .0003
        with self.assertRaises(ValueError):
            audit.movement(bad,tcp,self.host.world.u)
        for tick in (463,464,465,473,481,483):
            changed = tcp.copy()
            changed[tick,1,0,3] += .00002
            with self.assertRaises(ValueError):
                audit.movement(rec,changed,self.host.world.u)

    def test_unchanged_on_missing_grant(self):
        h = self.host
        rec = dict(self.data['recovery'],initial=h.origin,axis=h.world.u,steps=464,epoch=h.now.epoch,
                   events=self.ramp.events,complete=False,failed=False)
        verified = audit.movement(rec,np.stack(self.history),h.world.u)
        self.assertFalse(verified['reserved'])
        np.testing.assert_allclose(verified['applied_mm'],[1.2,1.2])
        with controller.development():
            self.assertIs(controller.bridge.Ramp,controller.Ramp)
        self.assertIs(controller.bridge.Ramp,controller.smooth.Ramp)
        self.assertIs(controller.bridge.drive,controller.drive)


class Records(unittest.TestCase):
    def test_spawned_worker_binds_its_own_directories_and_actuator(self):
        def inspect(port,jobs):
            p = exp.prior
            self.assertEqual((p.ID,p.OUT,p.LUA,p.SPEC),(exp.ID,exp.OUT,exp.LUA,exp.SPEC))
            self.assertIs(p.worker,exp.worker)
            with p.reserve.development():
                self.assertIs(exp.bridge.Ramp,exp.Ramp)
            return 'bound'
        with patch.object(exp,'WORKER',inspect),patch.object(exp,'read',return_value=dict(stage=exp.ID)):
            self.assertEqual(exp.worker(24780,[]),'bound')
        self.assertNotEqual(exp.prior.OUT,exp.OUT)
        self.assertIsNot(exp.reserve.Ramp,exp.Ramp)

    def test_matching_registered_controls(self):
        old = exp.prior
        cfg = exp.read(old.SPEC)
        current = exp.read(exp.SPEC)
        self.assertEqual(exp.sha(old.SPEC),old.PIN)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        self.assertEqual(current,dict(cfg,id=exp.ID,amendment=current['amendment']))
        self.assertEqual(cfg['controls'],[exp.control.ID]*4)
        self.assertFalse(cfg['qualification'] or cfg['independent_trials'])
        folder = exp.HOME/exp.control.ID
        self.assertEqual(cfg['physical'],exp.sha(folder/'lock.json'))
        for name,pin in zip(('recovery','dual'),cfg['scores'],strict=True):
            self.assertEqual(pin,exp.sha(folder/name/'summary.json'))
        for name,pin in current['parents'].items():
            self.assertEqual(pin,exp.sha(exp.HOME/name/'summary.json'))

    def test_first_attempt_retained_without_credit(self):
        folder = exp.HOME/exp.prior.ID
        p = folder/'refusal'
        self.assertEqual(exp.sha(p/'summary.json'),'889a40d16c00fbd5b057c73b7faf6ba1f8078543b4b385250e7d1f0ec6d331c9')
        q = exp.read(p/'summary.json')
        self.assertEqual(exp.sha(folder/'lock.json'),q['physical'])
        self.assertEqual(exp.sha(p/'scores.json'),q['scores'])
        self.assertEqual((q['matched'],q['steps'],q['authorized'],q['new_commands']),(4,1856,3,0))
        for path,pin in q['inputs'].items():
            self.assertEqual(exp.sha(exp.ROOT/path),pin)
        rows = exp.read(p/'scores.json')
        self.assertEqual(list(rows),list(exp.prior.SLOTS))
        for row in rows.values():
            self.assertTrue(row['prefix']['matched'])
            self.assertEqual(row['commanded_pairs'],0)
            self.assertLess(abs(row['difference_m']),1.e-12)


    def test_independently_verified_scores(self):
        folder = exp.HOME/exp.ID
        p = folder/'dual'
        self.assertEqual(exp.sha(p/'summary.json'),'581ea59a8a1f3350c18c463cbaa730c5ed9d602ff2d0493bc6b62dc2aa340e39')
        check = exp.read(p/'summary.json')
        rows = exp.read(p/'scores.json')
        self.assertEqual(check,dict(audit.summarize(rows),lock=exp.sha(p/'lock.json'),
            scores=exp.sha(p/'scores.json'),recovery_pin=exp.sha(folder/'recovery/summary.json')))
        self.assertEqual((check['paired_steps'],check['paired_images'],check['reserved']),(1856,136,3))
        self.assertEqual((check['steps'],check['third'],check['regressed_closures']),(1913,0,2))
        self.assertFalse(check['paired_progress'] or check['verified'] or check['complete'])
        proof = exp.read(folder/'recovery/summary.json')
        self.assertEqual(proof['physical'],exp.sha(folder/'lock.json'))
        self.assertEqual(proof['scores'],exp.sha(folder/'recovery/scores.json'))
        self.assertEqual((proof['exact'],proof['incorrect_requests'],proof['off_axis']),(8,0,0))
        for module in ('dual','recovery'):
            reg = exp.read(folder/module/'start.json')
            for path,pin in reg.get('inputs',{}).items():
                self.assertEqual(exp.sha(exp.ROOT/path),pin)
        for v in rows.values():
            self.assertEqual(v['lost'],10)
            if v['motion']['reserved']:
                np.testing.assert_allclose(v['motion']['actual_mm'],[0.,-.1],rtol=0.,atol=.01)
        bad = deepcopy(rows)
        bad['probe_2_0']['rows'][-1]['events'] = 2
        with self.assertRaises(ValueError):
            audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
