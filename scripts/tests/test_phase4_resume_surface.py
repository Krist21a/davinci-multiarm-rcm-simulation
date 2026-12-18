"""The single-view metal correction cannot bypass either independent position check."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_visual_resume_v4 as exp
import phase4_resume_surface as live
from phase4_resume_surface import dual,sensor


class FinalPosition(unittest.TestCase):
    def setUp(self):
        self.axis = np.array([0.,0.,1.])
        self.pose = np.column_stack([np.eye(3),np.zeros(3)])
        self.last = self.pose.copy()
        self.last[:,3] = .0019*self.axis
        self.o = dict(digest='one',prefix=7,v=self.axis,tip=np.zeros(3),
                      target=self.last[:,3],front=.00075*self.axis)
        self.receipt = dict(digest='one',delta_mm=.08)

    def test_calibration_and_schedule(self):
        settings = exp.read(exp.SPEC)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        folder = exp.HOME/'phase4_current_surface_v5'
        self.assertEqual(exp.sha(folder/'summary.json'),settings['surface'])
        fit = exp.read(folder/'fit.json')
        self.assertEqual(fit['material']['bias_mm'],sensor.MATERIAL_MM)
        self.assertEqual(fit['metal']['bias_mm'],sensor.METAL_MM)
        self.assertEqual(settings['scenarios'],list(live.SCENARIOS))
        self.assertEqual(settings['seed_base'],4241140)
        with patch.object(live,'BASE',return_value='third') as original:
            self.assertEqual(live.prepare(None,2,0,1,2),'third')
            original.assert_called_once_with(None,2,0,1,2)

    def test_refuse_both_disagreement_directions(self):
        def orientation(ref,front,model,pose,end):
            return dict(ok=bool(front[2]>.00065))
        def confirm(wall,delta):
            return dual.confirm(dict(self.o,front=wall*self.axis),dict(self.receipt,delta_mm=delta),
                                sensor.METAL_MM,None,self.pose,self.last,dict(axes=None),None)
        with (patch.object(dual.a.adjustment,'orientation',side_effect=orientation),
              patch.object(dual.a.path,'clearance',return_value=.68) as gap):
            confirm(.0007,.07)
            for direct,surface in ((.0006,.1),(.0007,-.1)):
                with self.assertRaises(ValueError):
                    confirm(direct,surface)
            gap.return_value = .39
            with self.assertRaises(ValueError):
                confirm(.0007,.07)

    def test_repetition_and_displaced_target(self):
        with patch.object(dual,'confirm') as confirm:
            for images in ([self.o]*4,
                [dict(self.o,digest=i,target=(.0019+.001*(i==3))*self.axis) for i in range(4)]):
                with self.assertRaises(ValueError):
                    dual.check_pair(images,[self.receipt]*2,sensor.METAL_MM,None,self.pose,self.last,None,None)
            confirm.assert_not_called()

    def test_optical_registration(self):
        optical = dict(edges=22,rays=2000,blade_samples=300,scatter_mm=.51,
             bias_mm=sensor.MATERIAL_MM,raw_m=self.o['front'].tolist(),tip_m=[0.,0.,0.],
             front_m=[0.,0.,.00083],delta_mm=.08)
        station = dict(cam_R=np.eye(3).tolist(),cam_t=[0.,0.,0.])
        def measure(item,digest='one'):
            return live.measurement(dict(result=dict(digest=digest,surface=item)),self.o,station)
        self.assertEqual(measure(optical)['digest'],'one')
        for evidence in [None,dict(optical,bias_mm=0.),dict(optical,rays=80),dict(optical,edges=2),
                         dict(optical,tip_m=[0.,0.,.0001]),dict(optical,delta_mm=.02)]:
            with self.assertRaises(ValueError):
                measure(evidence)
        with self.assertRaises(ValueError):
            measure(optical,'other')
