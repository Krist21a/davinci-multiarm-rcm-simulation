"""No new closure after missing confirmation or changed support, camera, latch or motor state."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_support_resume_v1 as exp

b = exp.bridge
audit = exp.independent


def episode():
    keys = ['recovery_0','recovery_1']
    arms = {k:dict(q=[.1]*6,joints=[0.,0.],jaw=0.) for k in (*b.SIDES,'psm2')}
    d = dict(recovery=dict(complete=True,failed=False,observed=keys,epoch=0,events=[],increments=[],
                           steps=355,checkpoint={}),
             third=dict(sensor=9,guards=[dict(arms=arms)],stamp=7.),
             hold=dict(arrival=dict(ids=['a'*64])),observations=dict(arrival=dict(digest='e'*64)),
             second_park=dict(digest='b'*64),second_post=dict(digest='c'*64))
    for i,key in enumerate(keys):
        now = dict(epoch=0,closed=True,parked=True,stamp=7.05+.05*i,tick=354+i,closures=2,sensor=9)
        m = dict(action='in_band')
        digest = str(i)*64
        current = dict(measurement=m,mode='baseline',baseline=dict(measurement=dict(m)),
                       transverse=dict(ids=['e'*64,digest],result=dict(guarded=dict(m))))
        d[key] = dict(arms=deepcopy(arms),before=now,after=dict(now),stamp=now['stamp'],steps=now['tick'],
                      q=arms['psm2']['q'],jaws=[0.,0.],main_serial=20,digest=digest,consumed=True,
                      decision=dict(action='in_band',transition='COMPLETE' if i else 'CONFIRM_SECOND_READ'),
                      shutter=dict(role='support',serial=i+1,sensor=9,stamp=now['stamp']),
                      event=dict(ids=['a'*64],reply=dict(current=current)))
    d['resume'] = dict(keys=keys,images={k:{} for k in keys},complete=True,arms=arms,serial=20,tick=355,source='b'*64)
    d['cycles'] = {}
    return d


class SupportResume(unittest.TestCase):
    def test_pinned_composition(self):
        batch = exp.inputs()
        self.assertEqual(batch['stage'],exp.ID)
        self.assertEqual(batch['closed_stage']['seed_base'],4241220)
        self.assertEqual([x.scenario for x in b.conditions(batch).values()],['nominal','relax_large']*2)
        self.assertEqual(b.Trial.handoff,b.NORMAL.handoff)
        with b.optics():
            self.assertIs(b.optical.Recovery,exp.confirmation.Recovery)
            self.assertIs(b.visual.live.span.baseline.near,b.visual.adaptive.near)
            self.assertIs(exp.visual.stage.current.closed,exp.base.closed)

    @patch.object(b.fixture,'checkpoint',return_value={})
    def test_require_fresh_same_pose(self,_):
        d = episode()
        self.assertEqual(b.confirmation(d),d['resume']['arms'])
        for fields in (dict(consumed=False),dict(digest='b'*64),dict(main_serial=21),dict(steps=353)):
            d = episode()
            d['recovery_1'].update(fields)
            with self.assertRaises(ValueError):
                b.confirmation(d)
        for path,value in ((('recovery','complete'),False),(('recovery','failed'),True),
                           (('recovery_1','shutter','serial'),1),
                           (('recovery_0','arms','psm1','jaw'),.1),
                           (('recovery_0','event','reply','current','mode'),'transverse'),
                           (('recovery_0','event','reply','current','baseline','measurement','action'),'missing'),
                           (('recovery_1','event','reply','current','transverse','result','guarded','action'),'would_pull')):
            d = episode()
            item = d
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            with self.assertRaises(ValueError):
                b.confirmation(d)

    @patch.object(b.fixture,'checkpoint',return_value={})
    def test_dynamic_time_and_separate_shutters(self,_):
        d = episode()
        old = b.clock.PAUSE
        with b.timeline(d),patch.object(b.clock.path,'approach',return_value=dict(
                prefix=5,steps=355,stamp=7.1,sensor=9,serial=2)):
            p = b.approach(d,2,None,None,None)
            self.assertEqual((p['serial'],p['auxiliary_serial']),(20,2))
            d['resume']['tick'] = 359
            with self.assertRaises(ValueError):
                b.approach(d,2,None,None,None)
        self.assertEqual(old,b.clock.PAUSE)
        d['recovery']['steps'] = 484
        with audit.schedule(d):
            self.assertEqual(audit.timing.AT,(195,299,534,638))
            self.assertEqual(audit.timing.FINISH,707)
        d['recovery']['steps'] = 518
        with self.assertRaises(ValueError),b.timeline(d):
            pass

    def test_no_support_completion_credit_for_failed_challenge(self):
        for batch in (exp.last,exp.base):
            rows = exp.read(exp.HOME/batch.ID/'recovery/scores.json')
            for row in rows.values():
                self.assertEqual(audit.successful_hold(row['recovery']),row['verified'])
            rec = deepcopy(rows['probe_0_0']['recovery'])
            rec['shots'][-1]['physical']['outer_stable'] = False
            self.assertFalse(audit.successful_hold(rec))
