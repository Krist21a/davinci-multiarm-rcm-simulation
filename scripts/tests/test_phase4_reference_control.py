"""Check actual process choice inside V14 worker contexts, pre-motion evidence and scope."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_resume_v14 as exp
import audit_phase4_visual_resume_v14 as independent
import phase4_reference_route as route
from phase4_reference_control import action,paused,guarded,validate


class ReferenceControl(unittest.TestCase):
    def test_real_opens_and_unmodified_history(self):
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
                with independent.registration_scope():
                    self.assertEqual(route.plan(),expected)
                route.replay.predict(exp,'dry')
        with patch.object(exp.live,'worker',live),patch.object(exp.control.audit,'predict',replay):
            exp.worker(24780,[])
            independent.run(SimpleNamespace(workers=1,out=exp.OUT,stage_dir=exp.STAGE,predict='dry',score=None))
        self.assertIs(action.paused,before)
        self.assertEqual(opened,[route.WORKER]*2)
        self.assertEqual(paused.WORKER,historical)
        self.assertEqual(route.plan(),expected)

    def test_unmeasured_reference_stops_before_motion(self):
        for receipt in (None,dict(mode='axis',calls=1,rays=0,changed=0),
                        dict(mode='axis',calls=2,rays=10,changed=4)):
            veto = SimpleNamespace(phase='review')
            with self.assertRaises(paused.fsm.Stop):
                guarded(veto,dict(wide=dict(reference=True,raw_action='UNCUT',sampling=receipt)),{},0)
            self.assertEqual(veto.phase,'stopped')
        good = dict(reference=True,raw_action='UNCUT',sampling=dict(mode='axis',calls=1,rays=10,changed=8))
        validate(good,True)
        with self.assertRaises(paused.fsm.Stop):
            validate(good,False)

    def test_only_fresh_slots_and_reference_intervention(self):
        spec = exp.read(exp.SPEC)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        self.assertEqual(spec['previous'],exp.sha(exp.HOME/exp.previous.ID/'resume/summary.json'))
        old = exp.read(exp.previous.SPEC)
        self.assertEqual(spec['seed_base'],old['seed_base']+old['n'])
        for k in old.keys()-{'id','inherit','seed_base','previous'}:
            self.assertEqual(spec[k],old[k])
        for name,module in [('reference_segments',exp.sequence.evidence),('reference_sequence',exp.sequence)]:
            self.assertEqual(spec[name],exp.sha(exp.HOME/module.ID/'summary.json'))
