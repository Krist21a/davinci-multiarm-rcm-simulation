"""Visible-border measurement must preserve support and stop on genuine imposed shifts."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_span_plane_replay as study
from phase4_span_plane_replay import sensor,read,sha,drift,inject


class BorderDepth(unittest.TestCase):
    def setUp(self):
        self.x,self.y = np.meshgrid(np.arange(600,616),np.arange(480,487))
        self.good = np.ones_like(self.x,dtype=bool)
        self.z = .13+(self.x-607)*.00005-(self.y-483)*.00010

    def test_original_ray_and_distinct_samples(self):
        result,info = sensor.depth_at_ray(self.x,self.y,self.z,self.good,.13)
        self.assertAlmostEqual(result,.13,places=10)
        self.assertEqual(info['n'],112)
        self.assertLess(info['scatter_mm'],1.e-8)
        for a in (self.x,self.y,self.z):
            a[:,0] = a[:,1]
        self.good[1,4] = False
        self.z[1,4] = np.nan
        result,info = sensor.depth_at_ray(self.x,self.y,self.z,self.good,.13)
        self.assertEqual(info['n'],104)
        self.assertAlmostEqual(result,.13,places=10)

    def test_refuse_bad_support_depth_and_excessive_change(self):
        incomplete = self.good.copy()
        incomplete[:2] = False
        for x,y,z,mask in [(self.x,self.y,self.z,incomplete),
                           (self.x,self.y,self.z+.0004,self.good),
                           (self.x,self.y,self.z+np.nan,self.good),
                           (self.x,self.y,.13+.001*(self.x-607),self.good),
                           (self.x,self.y*0,self.z,self.good),
                           (self.x,self.x,self.z,self.good)]:
            with self.assertRaises(ValueError):
                sensor.depth_at_ray(x,y,z,mask,.13)

    def test_original_limits_applied_on_both_sides(self):
        points = np.zeros((2,6,3))
        points[...,2] = .130
        points[1,:,0] = .014
        self.assertEqual(inject(points),4)
        self.assertTrue(drift(points,points)['ok'])
        for side in range(2):
            at_limit = points.copy()
            at_limit[side,2,2] += .000399
            self.assertTrue(drift(points,at_limit)['ok'])
            at_limit[side,2,2] += .000002
            self.assertFalse(drift(points,at_limit)['ok'])
            moved = points.copy()
            moved[side,:,0] += .00016
            self.assertFalse(drift(points,moved)['ok'])
            moved[side,::2,0] -= .00032
            self.assertFalse(drift(points,moved)['ok'])
        self.assertIsNone(drift(None,points))

    def test_every_prior_frame_preserved(self):
        root = study.HOME/study.ID
        report = read(root/'summary.json')
        plan = read(root/'start.json')
        lock = read(root/'lock.json')
        scores = read(root/'scores.json')
        self.assertEqual(sha(root/'summary.json'),
                         '28cfe82199b6ed74d60353043227fcb2522bb7c25172aa0979f3adde0e36ce26')
        self.assertEqual(sha(root/'lock.json'),report['lock'])
        self.assertEqual(sha(root/'scores.json'),report['scores'])
        self.assertEqual(sha(root/'start.json'),lock['start'])
        self.assertEqual(study.PINS,plan['controls'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for k,v in study.summary(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['passed'])
        self.assertEqual(report['frames'],223)
        self.assertEqual(report['original']['ok'],222)
        self.assertEqual(report['fitted']['ok'],223)
        self.assertEqual(report['controls'],892)
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        event = scores[study.live.ID]['probe_0_0']['adjusted']
        self.assertFalse(event['accepted'] or event['original']['ok'])
        self.assertEqual(event['refusal'],'visible support drift')
        self.assertGreater(event['original']['worst_mm'],.40)
        self.assertLess(event['fitted']['worst_mm'],.20)
        event['controls'] = 3
        self.assertFalse(study.summary(scores)['passed'])
        event['controls'] = 4
        event['matched'] = False
        self.assertFalse(study.summary(scores)['passed'])
        scores.popitem()
        with self.assertRaises(ValueError):
            study.summary(scores)


if __name__=='__main__':
    unittest.main()
