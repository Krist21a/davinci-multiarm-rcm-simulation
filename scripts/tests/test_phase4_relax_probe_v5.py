"""Closed second-return rehearsal must keep the registered panel and original support vetoes."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v5 as exp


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
