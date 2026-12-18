"""The same-exposure requirement must not affect other views or allow a missing surface."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_second_live as stage


class SecondLive(unittest.TestCase):
    def setUp(self):
        self.station = dict(cam_R=np.eye(3).tolist(),cam_t=[.1,.2,.3])
        self.o = dict(digest='x',tip=np.array([.1,.2,.4]),front=np.array([.1,.201,.4]),v=np.eye(3)[1])
        self.m = dict(edges=16,rays=3500,blade_samples=550,scatter_mm=.5,
                      tip_m=[0.,0.,.1],raw_m=[0.,.001,.1],neutral_m=[0.,.00107,.1],difference_mm=.07)
        self.frame = dict(result=dict(digest='x',second_surface=self.m))

    def test_current_pose(self):
        self.assertEqual(stage.measurement(self.frame,self.o,self.station),dict(self.m,digest='x'))
        for change in (dict(edges=13),dict(rays=1199),dict(blade_samples=219),dict(scatter_mm=.85),
                       dict(difference_mm=.06),dict(neutral_m=[.001,.00107,.1]),
                       dict(raw_m=[.01,.001,.1]),dict(tip_m=[0.,0.,.101])):
            shot = dict(result=dict(digest='x',second_surface=dict(self.m,**change)))
            with self.assertRaises(ValueError):
                stage.measurement(shot,self.o,self.station)
        for shot in (dict(result={}),dict(result=dict(digest='y',second_surface=self.m))):
            with self.assertRaises(ValueError):
                stage.measurement(shot,self.o,self.station)

    def test_scope(self):
        old = stage.eyes.channel
        with stage.development(),stage.current.development():
            self.assertIs(stage.eyes.channel,stage.sensor.channel)
            self.assertIs(stage.control.prepare,stage.prepare)
            self.assertIs(stage.control.policy.closed_start,stage.closed)
        self.assertIs(stage.eyes.channel,old)
        self.assertIs(stage.current.prepare,stage.PREPARE)
        self.assertIs(stage.current.closed,stage.CLOSED)

    def test_worker_fails_closed_and_ignores_later_stages(self):
        item = dict(chart=dict(state='near'),landmark=dict(prefix=3))
        with (patch.object(stage.sensor,'ORIGINAL',return_value=item),
              patch.object(stage.sensor.sensor,'observe',side_effect=ValueError) as extra):
            result = stage.sensor.observe((),None)
            self.assertIsNone(result['second_surface'])
            for prefix in (5,7):
                item['landmark']['prefix'] = prefix
                self.assertIs(stage.sensor.observe((),None),item)
            extra.assert_called_once()
