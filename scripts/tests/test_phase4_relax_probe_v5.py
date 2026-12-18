"""Closed second-return rehearsal must keep the registered panel and original support vetoes."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v5 as exp
import phase4_relax_refusal_audit as review


class PairedPreloadRehearsal(unittest.TestCase):
    def test_physical_and_optical_parents(self):
        batch = exp.inputs()
        self.assertEqual(batch['stage'],exp.ID)
        self.assertEqual(batch['closed_stage']['seed_base'],4241192)
        self.assertEqual(batch['joint']['preload_sha256'],
                         exp.read(exp.HOME/exp.preload.ID/'summary.json')['preload'])
        self.assertEqual(batch['shutter'],exp.read(exp.HOME/exp.visual.ID/'registration.json')['shutter'])
        cases = exp.live.conditions(batch)
        self.assertEqual([(c.guide_band_m,c.scenario) for c in cases.values()],
            [(.0005,'nominal'),(.0001,'relax_large'),(.0015,'nominal'),(None,'relax_large')])
        self.assertEqual([len(exp.live.fixture.recipe(c)) for c in cases.values()],[0,10,0,10])
        wrong = deepcopy(batch)
        wrong['binding']['relax_protocol']['slots'].reverse()
        with self.assertRaisesRegex(ValueError,'changed rehearsal conditions'):
            exp.live.conditions(wrong)

    def test_live_bindings_are_scoped(self):
        base,view = exp.live,exp.visual
        prior = (base.Trial,exp.span.depth.channel,view.stage.current.prepare,exp.policy.correction)
        def check_worker(out,lua,port,jobs):
            self.assertEqual((out,lua,port,jobs),(exp.OUT,exp.LUA,24780,[]))
            self.assertIs(base.Trial,exp.Trial)
            self.assertIs(exp.span.depth.channel,exp.border.channel)
            self.assertIs(exp.policy.correction,exp.correction)
            self.assertIs(view.stage.current.prepare,view.stage.prepare)
            self.assertIs(view.stage.eyes.channel,view.stage.sensor.channel)
            self.assertIs(view.control.route.development,view.terminal.active)
            self.assertIs(base.s.visit,exp.action.clock.visit)
        with patch.object(base,'worker',check_worker):
            exp.worker(24780,[])
        self.assertEqual((base.Trial,exp.span.depth.channel,view.stage.current.prepare,exp.policy.correction),prior)
        self.assertIs(exp.Trial.close_once,base.original.Trial.close_once)
        self.assertIs(exp.Trial.load,exp.preload.exp.Setting.load)

    def test_optical_proof_precedes_fixture(self):
        trial = exp.Trial.__new__(exp.Trial)
        trial.data = dict(pair=dict(wide=dict(reference=True,raw_action='UNCUT',
            sampling=dict(mode='axis',calls=1,rays=10,changed=0))),
            adjustment=dict(proposal=dict(choice=dict(registration=dict(mode='midpoint')))),
            follow=dict(proof=dict(second_surface=[{},{}])))
        with exp.optics(),patch.object(exp.live.Trial,'challenge') as run:
            trial.challenge()
            run.assert_called_once()
            trial.data['follow']['proof']['second_surface'].pop()
            with self.assertRaisesRegex(ValueError,'route not exercised'):
                trial.challenge()
            run.assert_called_once()

    def test_no_recovery_credit_for_four_refusals(self):
        root = exp.HOME/exp.ID
        out = root/'recovery'
        self.assertEqual(exp.sha(out/'summary.json'),'ed7d2a5c4ded3294c2ba688ec5c99f009d3746279b0531005b458d7a11f780ef')
        self.assertEqual(exp.sha(root/'lock.json'),review.RAW)
        self.assertEqual(exp.sha(out/'lock.json'),review.VISION)
        for folder in ('audit','continuation','chain','recovery'):
            self.assertEqual(exp.read(root/folder/'lock.json')['start'],exp.sha(root/folder/'start.json'))
        self.assertEqual(exp.inputs(),exp.read(root/'registration.json'))
        self.assertEqual(exp.read(root/'outcomes.json'),dict.fromkeys(exp.SLOTS,'rejected'))
        rows = exp.read(out/'scores.json')
        s = exp.read(out/'summary.json')
        self.assertEqual(s,dict(review.summarize(rows,exp.inputs()),lock=review.VISION,physical=review.RAW,
            scores=exp.sha(out/'scores.json'),scorer=exp.sha(Path(exp.audit.__file__)),
            parent=exp.sha(Path(exp.audit.chain.__file__))))
        self.assertEqual((s['safe'],s['injected'],s['active_requests'],s['complete_cuts']),(4,0,0,0))
        self.assertEqual(s['unscored_tip_pose'],[[exp.SLOTS[1],'confirm']])
        self.assertFalse(s['passed'] or s['qualification'])
        for row in rows.values():
            self.assertEqual((row['closures'],row['damage']['lost'],row['verified']),(0,0,False))
        bad = deepcopy(rows)
        bad[exp.SLOTS[1]]['entry']['confirm']['accurate'] = True
        with self.assertRaisesRegex(ValueError,'claimed unobserved pose'):
            review.summarize(bad,exp.inputs())

    def test_last_pose_can_only_be_absent_after_a_stopped_support_check(self):
        d = dict(observations=dict(reference={},stage={},arrival=dict(q=[0]),
            confirm=dict(steps=145,q=[0],consumed=True)),scoring_sidecars=dict(arrival={}),
            hold=dict(arrival={},confirm=dict(timing=dict(functional=False),
                      reply=dict(current=dict(measurement=dict(action='missing'))))),
            spent=False,closures=0,released=False)
        r = dict(passed=False,error='visual support refused at confirm',outcome='rejected',
                 moves=[dict(closed=True,accepted=True)])
        self.assertTrue(review.refused(d,r,145))
        for change in (dict(passed=True),dict(moves=r['moves']*2),dict(error='support alarm')):
            with self.assertRaisesRegex(ValueError,'missing scoring pose'):
                review.refused(d,dict(r,**change),145)
        with self.assertRaisesRegex(ValueError,'missing scoring pose'):
            review.refused(d,r,146)
