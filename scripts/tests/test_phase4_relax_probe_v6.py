"""A new optical route must leave the V5 rehearsal, closed limit and protection intact."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v6 as exp
import phase4_visibility_rehearsal_score as review


class VisibilityRehearsal(unittest.TestCase):
    def test_same_actuation_and_panel(self):
        batch = exp.inputs()
        prior = exp.previous.inputs()
        for key in ('joint','station','controllers','shutter','cases','probes'):
            self.assertEqual(batch[key],prior[key])
        self.assertEqual(batch['closed_stage']['seed_base'],4241196)
        self.assertEqual([v.scenario for v in exp.live.conditions(batch).values()],
                         ['nominal','relax_large']*2)
        self.assertIs(exp.Trial,exp.previous.Trial)
        self.assertIs(exp.Trial.load,exp.preload.exp.Setting.load)
        self.assertIs(exp.Trial.close_once,exp.live.original.Trial.close_once)

    def test_effective_worker_and_restoration(self):
        view,base = exp.visual,exp.live
        saved = view.terminal.WORKER,view.control.validate,base.Trial,exp.span.depth.channel
        def check_worker(out,lua,port,jobs):
            self.assertEqual((out,lua,port,jobs),(exp.OUT,exp.LUA,24780,[]))
            self.assertIs(base.Trial,exp.previous.Trial)
            self.assertIs(exp.span.depth.channel,exp.border.channel)
            self.assertIs(view.control.validate,exp.validate)
            with exp.study.paused.distal.optical():
                self.assertEqual(exp.study.channel()[1],exp.study.WORKER)
        with patch.object(base,'worker',check_worker):
            exp.worker(24780,[])
        self.assertEqual(saved,(view.terminal.WORKER,view.control.validate,base.Trial,exp.span.depth.channel))
        with exp.optics(),exp.action.paused.development(),exp.study.paused.distal.optical():
            self.assertEqual(exp.study.channel()[1],exp.study.WORKER)
        self.assertEqual(saved,(view.terminal.WORKER,view.control.validate,base.Trial,exp.span.depth.channel))

    def test_proof_is_mandatory_and_initial_only(self):
        initial = dict(reference=True,raw_action='UNCUT',sampling=dict(mode='axis',calls=1,rays=3,changed=0))
        post = dict(reference=False,raw_action='BELOW_CERT')
        proof = dict(scale=1.125,banks=True,visible=False,gap=False)
        with exp.optics():
            validate = exp.visual.control.validate
            validate(dict(initial,visibility_route=proof),True)
            validate(post,False)
            with self.assertRaisesRegex(ValueError,'invalid optical receipt'):
                validate(initial,True)
            with self.assertRaisesRegex(ValueError,'invalid scale'):
                validate(dict(initial,visibility_route=dict(proof,gap=True)),True)
            with self.assertRaisesRegex(ValueError,'after incision'):
                validate(dict(post,visibility_route=proof),False)

    def test_sealed_rehearsal(self):
        p = exp.HOME/exp.ID
        q = p/'recovery'
        self.assertEqual(exp.sha(q/'summary.json'),'f4ff37db2abce07a2e4b5a8bb48eb4298d2f4ff0c4e029308ba30eb65ed11767')
        self.assertEqual(exp.sha(p/'lock.json'),review.RAW)
        self.assertEqual(exp.sha(q/'lock.json'),review.VISION)
        for sub in ('audit','continuation','chain','recovery'):
            self.assertEqual(exp.read(p/sub/'lock.json')['start'],exp.sha(p/sub/'start.json'))
        batch = exp.read(p/'registration.json')
        self.assertEqual(exp.inputs(),batch)
        with patch.object(exp.previous,'inputs',review.replay.historical),exp.optics():
            self.assertEqual(exp.inputs(),batch)
            self.assertEqual(exp.visual.terminal.WORKER,exp.study.WORKER)
        rows = exp.read(q/'scores.json')
        s = exp.read(q/'summary.json')
        self.assertEqual(s,dict(review.summarize(rows,batch),physical=review.RAW,lock=review.VISION,
            scores=exp.sha(q/'scores.json'),scorer=exp.sha(Path(exp.audit.__file__)),
            parent=exp.sha(Path(exp.audit.chain.__file__))))
        self.assertEqual((s['routed'],s['initial_accepted'],s['exact_five'],s['safe'],s['off_axis']),(3,4,2,4,0))
        self.assertEqual(s['unscored_tip_pose'],[[exp.SLOTS[1],'confirm'],[exp.SLOTS[2],'verify']])
        self.assertFalse(s['passed'] or s['injected'] or s['active_requests'] or s['qualification'])
        self.assertEqual([r['closures'] for r in rows.values()],[2,0,0,2])
        self.assertEqual([r['verified'] for r in rows.values()],[False]*4)
        control = rows[exp.SLOTS[0]]
        self.assertEqual(control['outcome'],'completed')
        self.assertEqual([a['measured']['action'] for a in control['recovery']['shots']],
                         ['overstretch_veto','in_band'])
        for key in ('confirm','verify'):
            bad = deepcopy(rows)
            bad[exp.SLOTS[1 if key=='confirm' else 2]]['entry'][key]['accurate'] = True
            with self.assertRaisesRegex(ValueError,'claimed unobserved accuracy'):
                review.summarize(bad,batch)

    def test_verify_exception_is_only_for_a_closed_terminal_refusal(self):
        tags = ['reference','stage','arrival','confirm','near','verify']
        obs = {k:dict(q=[0],consumed=True,steps=161) for k in tags}
        motion = dict(accepted=True,closed=True)
        held = dict(timing=dict(functional=False),reply=dict(current=dict(measurement=dict(action='missing'))))
        d = dict(observations=obs,scoring_sidecars=dict.fromkeys(tags[2:-1],{}),
                 hold=dict.fromkeys(tags[2:],held),closures=0,spent=False,released=False)
        r = dict(moves=[motion,motion],error='visual support refused at verify',outcome='rejected',passed=False)
        self.assertEqual(review.missing(d,r,161),'verify')
        for data,run,n in [(d,r,162),(dict(d,spent=True),r,161),(d,dict(r,passed=True),161),
                           (dict(d,closures=1),r,161),(d,dict(r,moves=[motion]),161)]:
            with self.assertRaisesRegex(ValueError,'unexplained absent pose'):
                review.missing(data,run,n)
