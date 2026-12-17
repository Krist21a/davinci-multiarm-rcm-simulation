"""Only the first new closed view can move the camera once. Two more commands belong to fixtures."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_field_step_v1 as exp
from run_phase4_field_step_v1 import HOME,read,sha,live
from test_phase4_view_feedback import frame
from test_phase4_field_contour import synthetic


class FirstMove(unittest.TestCase):
    def test_registration(self):
        cfg = read(exp.SPEC)
        self.assertEqual(exp.PIN,sha(exp.SPEC))
        self.assertEqual(cfg['contour'],sha(HOME/'phase4_field_contour_v1/summary.json'))
        self.assertEqual(cfg['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(cfg['scenarios'],list(live.SCENARIOS))
        self.assertEqual(cfg['seed_base'],4241120)
        self.assertEqual(live.script(),exp.previous.live.script())

    def test_one_use_envelope(self):
        ref = live.feedback.Exposure(17.65,353,0,5,live.HOME,True,True,2)
        live.check_change('offset',ref,live.OFFSET,False)
        at = replace(ref,tick=354,stamp=17.7)
        target = (3.,-1.25,.08)
        live.check_change('optical',at,target,False)
        live.check_change('restore',replace(at,tick=355,epoch=1,ecm=target),live.HOME,True)
        for wrong in [ref,replace(at,closed=False),replace(at,parked=False),replace(at,epoch=1)]:
            with self.assertRaises(ValueError):
                live.check_change('optical',wrong,target,False)
        for wrong in [(3.,-1.3,.08),live.OFFSET,(3.,-1.,.08000001),live.HOME]:
            with self.assertRaises(ValueError):
                live.check_change('optical',at,wrong,False)
        with self.assertRaises(ValueError):
            live.check_change('optical',at,target,True)

    def test_no_motion_without_fresh_target(self):
        at = live.feedback.Exposure(17.7,354,0,5,live.HOME,True,True,2)
        def measure(i,pixels):
            return dict(image=i,view=frame(tool=False))
        a = live.read_image(measure,0,synthetic([636]))
        b = live.read_image(measure,1,synthetic([636]))
        self.assertEqual(live.decide(a,b,at,np.eye(3),np.zeros(3)),dict(status='STATIONARY'))
        for obs in [live.read_image(measure,1,synthetic([])),live.read_image(measure,1,synthetic([620,652]))]:
            with self.assertRaises(ValueError):
                live.decide(a,obs,at,np.eye(3),np.zeros(3))
