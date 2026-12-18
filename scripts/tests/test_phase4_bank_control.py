"""Verify local V16 routing for collection and prediction and fail closed on a missing bank."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_resume_v16 as exp
import phase4_reference_route as route
from phase4_reference_control import action,paused
from phase4_bank_control import validate,study,WORKER


class TerminalProcess(unittest.TestCase):
    def test_live_and_replayed_process(self):
        before = action.paused
        historical = paused.WORKER
        expected = route.plan()
        opened = []
        def inspect(*args):
            opened.append(route.channel()[1])
            self.assertEqual(paused.WORKER,historical)
        def live(*args):
            with action.paused.development(),paused.distal.optical():
                inspect()
        def replay(*args):
            with action.paused.development(),patch.object(route.replay.prior,'predict',inspect):
                with exp.terminal.historical(),exp.independent.registration_scope():
                    self.assertEqual(route.plan(),expected)
                route.replay.predict(exp,'dry')
        with patch.object(exp.live,'worker',live),patch.object(exp.control.audit,'predict',replay):
            exp.worker(24780,[])
            exp.run(SimpleNamespace(workers=1,out=exp.OUT,stage_dir=exp.STAGE,predict='dry',score=None))
        self.assertIs(action.paused,before)
        self.assertEqual(opened,[WORKER]*2)
        self.assertEqual(paused.WORKER,historical)
        self.assertEqual(route.plan(),expected)

    def test_unverified_or_misplaced_target(self):
        rows = exp.read(exp.HOME/study.ID/'scores.json')
        p = rows['phase4_visual_resume_v15/probe_1_0']['proof']
        w = dict(reference=False,raw_action='TARGET_CERT',epoch=4,tick=37,distal=p,
                 s_hat_mm=p['revised']['mm'],interval_mm=p['revised']['interval'])
        validate(w,False)
        for k,v in [('epoch',3),('tick',36),('distal',{}),('s_hat_mm',p['original']['mm']),
                    ('interval_mm',p['original']['interval'])]:
            with self.assertRaises((ValueError,paused.fsm.Stop)):
                validate(dict(w,**{k:v}),False)
        bad = deepcopy(w)
        bad['distal']['original']['status'] = 'UNKNOWN'
        with self.assertRaisesRegex(ValueError,'invalid projection'):
            validate(bad,False)

    def test_no_change_through_cutting(self):
        spec = exp.read(exp.SPEC)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        self.assertEqual(spec['previous'],exp.sha(exp.HOME/exp.previous.ID/'resume/summary.json'))
        old = exp.read(exp.previous.SPEC)
        self.assertEqual(spec['seed_base'],old['seed_base']+old['n'])
        for k in old.keys()-{'id','inherit','seed_base','previous'}:
            self.assertEqual(spec[k],old[k])
        for name,module in [('bank_calibration',study.prior),('bank_projection',study)]:
            self.assertEqual(spec[name],exp.sha(exp.HOME/module.ID/'summary.json'))
