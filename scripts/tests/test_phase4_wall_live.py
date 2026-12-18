"""V9 may consume only four matching observations, and only for the third preparation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_wall_live as live


class WallBinding(unittest.TestCase):
    def test_bind_ray_and_frame(self):
        u,v,_ = np.eye(3)
        R = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        o = dict(digest='image',prefix=5,u=R@u,v=R@v)
        m = dict(rays=24,edges=14,u=u.tolist(),original=v.tolist(),heading=v.tolist(),uncertainty_px=.10)
        item = dict(digest='image',jaw='closed',direction_wall=m)
        read = lambda x: live.measurement(dict(result=x),o,R)
        self.assertEqual(read(item),dict(digest='image',axis=o['v'].tolist()))
        for change in [dict(digest='other'),dict(jaw='open'),dict(direction_wall=None)]:
            with self.assertRaises(ValueError):
                read(dict(item,**change))
        for change in [dict(rays=23),dict(edges=13),dict(original=u.tolist()),dict(u=(-u).tolist()),
                       dict(uncertainty_px=np.nan),dict(heading=[0.,np.nan,1.])]:
            with self.assertRaises(ValueError):
                read(dict(item,direction_wall=dict(m,**change)))

    def test_no_wall_fallback(self):
        camera = live.eye
        primary = dict(chart=dict(state='near'),landmark=dict(prefix=5),jaw='closed')
        with (patch.object(camera.previous,'observe',return_value=primary),
              patch.object(camera.wall,'measure',side_effect=ValueError('occluded')) as measure):
            self.assertEqual(camera.observe(None,None),dict(primary,direction_wall=None))
            primary['landmark']['prefix'] = 7
            self.assertIs(camera.observe(None,None),primary)
            primary['landmark']['prefix'] = 5
            primary['jaw'] = 'open'
            self.assertIs(camera.observe(None,None),primary)
            measure.assert_called_once()

    def test_channel_scope(self):
        original = live.live.budget.rim.channel
        with live.development(),live.live.development():
            self.assertIs(live.live.budget.rim.channel,live.eye.channel)
            self.assertIs(live.live.BASE,live.prepare)
            with patch.object(live,'ORIGINAL',return_value='unchanged') as baseline:
                self.assertEqual(live.prepare(None,3,None,None,None),'unchanged')
                baseline.assert_called_once_with(None,3,None,None,None)
        self.assertIs(live.live.budget.rim.channel,original)
        self.assertIs(live.live.BASE,live.ORIGINAL)
