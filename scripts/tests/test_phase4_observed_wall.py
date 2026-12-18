"""Real current images, missing pairs and all direction counterexamples remain accountable."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_observed_wall_replay as first
import phase4_observed_wall_v2_replay as second
import phase4_observed_wall_v3_replay as third
from phase4_observed_wall_replay import sensor,read,sha


class ObservedWall(unittest.TestCase):
    def test_plane_uses_measured_rays(self):
        r = np.array([.1,.2,1.])
        points = np.tile(r*.13,(30,1))
        v = np.array([0.,0.,1.])
        np.testing.assert_allclose(sensor.project(r,v,points),r*.13)
        for bad in (points[:23],points*np.nan,points*2.):
            with self.assertRaises(ValueError):
                sensor.project(r,v,bad)
        with self.assertRaises(ValueError):
            sensor.project(r,np.array([1.,0.,0.]),points)

    def test_every_pose_group(self):
        ref = dict(digest='ref',axes=np.eye(3))
        parked = [dict(u=[1.,0.,0.],v=[0.,1.,0.]) for _ in range(2)]
        plan = dict(prefix=5,digests=['a','b'],views=parked)
        obs = [dict(digest=str(i),prefix=5,u=np.eye(3)[0],v=np.eye(3)[1]) for i in range(4)]
        measures = [dict(digest=str(i),axis=[0.,1.,0.]) for i in range(4)]
        third.local.estimate(plan,obs,ref,measures)
        with self.assertRaises(ValueError):
            third.local.estimate(plan,obs,ref,measures[::-1])
        with self.assertRaises(ValueError):
            third.local.estimate(plan,obs,ref,measures[:-1])

    def test_reproduction(self):
        for module,pin,lock,passed in [
            (first,'232fa375584a4194fe941a042e4e1ae57bc04f30fbf2e849268b2570d7003620','a0be34fe0cab884c51404874a79d8e5dd799981e82f6857b1469d997e6829ab8',True),
            (second,'3330523190e5a2690caf39fbdaa9f54c56ce5ec42502a58cd0833a17cbda398f','1ffbb53958d665f1dea24a28320aa081a5fb16d3d781ae8a5846bbdda38aeb59',False),
            (third,'06e303f08c602f50b6d74fa37c06a8f998eac2a6fad99c9ef8d19854078d48aa','62cb761653817b400ed9270a623743a40b05a1bcc1fc379484cb77e4c9deda5e',True)]:
            root = module.HOME/module.ID
            self.assertEqual(sha(root/'summary.json'),pin)
            self.assertEqual(sha(root/'lock.json'),lock)
            self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
            self.assertEqual(read(root/'start.json'),module.registration())
            rows = read(root/'scores.json')
            stats = module.summarize(rows)
            self.assertEqual(read(root/'summary.json'),dict(stats,lock=lock,scores=sha(root/'scores.json')))
            self.assertEqual(stats['passed'],passed)
            self.assertEqual((stats['frames'],stats['measured'],stats['invalid'],stats['recovered']),
                             (104,104,78,3))
            self.assertFalse(stats['authority'] or stats['qualification'])
        self.assertEqual(stats['stats']['wall']['false_accepts'],0)
        self.assertEqual(stats['stats']['wall']['false_refusals'],3)
        bad = deepcopy(rows)
        test = next(t for c in bad.values() if c for t in c['tests'] if not t['valid'])
        test['valid'] = True
        with self.assertRaises(ValueError):
            third.summarize(bad)
