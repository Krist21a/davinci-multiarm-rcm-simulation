"""Exercise physical camera identity and image-only displacement before loading simulation data."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_view_replay as replay
import phase4_view_session as session


class FullField(unittest.TestCase):
    def test_image_only(self):
        rng = np.random.default_rng(3141)
        rgb = rng.integers(0,256,(960,1280,3),dtype=np.uint8)
        z = np.full((960,1280),.115,np.float32)
        reference = rgb,z,z>0
        seen = replay.track(reference,(np.roll(rgb,(-28,60),(0,1)),z,z>0))
        self.assertEqual(seen['delta_px'],[60,-28])
        self.assertGreater(seen['correlation'],.99)
        self.assertFalse(seen['foreground'])
        depth = z.copy()
        depth[80:155,510:595] = .034
        depth[460,510] = .033
        alt = replay.track(reference,(rgb,depth,depth>0))
        self.assertEqual(alt['delta_px'],[0,0])
        self.assertEqual(len(alt['foreground']),1)
        self.assertEqual(alt['foreground'][0]['center'],[552.,117.])
        with self.assertRaises(ValueError):
            replay.track((np.zeros_like(rgb),z,z>0),reference)

    def test_locked(self):
        w = object.__new__(session.World)
        w.locked = True
        for command in ('setGrip','setRCMTarget','setToolPose','setToolTarget','homeRCM'):
            with self.assertRaises(ValueError):
                w.call(command,1,0)
        at = session.camera.feedback.Exposure(17.65,353,0,7,session.HOME,True,True,2)
        w.sim = Mock()
        for state in (replace(at,epoch=1),replace(at,parked=False),replace(at,closed=False),replace(at,closures=3)):
            with self.assertRaises(ValueError):
                w.change(session.OFFSET,state)
        with self.assertRaises(ValueError):
            w.change((1.,1.,.08),at)
        self.assertFalse(w.sim.mock_calls)

    def test_development_layout(self):
        probes = {str(i):dict(band=b) for i,b in enumerate((.0005,.0001,.0015,None))}
        batch = dict(cases=list(probes),probes=probes,binding=dict(camera=list(session.HOME),
                     field_protocol=dict(scenarios=list(session.SCENARIOS))))
        plan = session.conditions(batch)
        self.assertEqual([v.scenario for v in plan.values()],list(session.SCENARIOS))
        self.assertEqual(plan['0'].guide_band_m,.0005)
        self.assertTrue(all(v.slot.startswith('field') for v in plan.values()))
        batch['cases'].reverse()
        with self.assertRaises(ValueError):
            session.conditions(batch)
