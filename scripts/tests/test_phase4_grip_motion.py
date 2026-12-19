"""Displacement and grip visibility must remain distinct from slip or bilateral control."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_left_motion_screen as motion
import phase4_grip_sightlines as sight
from phase4_left_motion_screen import eye,HOME,read,sha


class GripMotion(unittest.TestCase):
    def verify(self,module,pin,seal):
        p = HOME/module.ID
        self.assertEqual(sha(p/'summary.json'),pin)
        self.assertEqual(sha(p/'lock.json'),seal)
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'start.json'),module.plan())
        rows = read(p/'scores.json')
        report = module.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(report,scores=sha(p/'scores.json'),lock=seal))
        self.assertFalse(report['authority'] or report['qualification'])
        return report,rows

    def test_direction_needs_agreement(self):
        self.assertEqual(eye.jointly(-.25,-.34),'outward')
        self.assertEqual(eye.jointly(.25,.34),'inward')
        self.assertEqual(eye.jointly(-.12,.12),'quiet')
        for bad in (None,np.inf,.12,-.25,.7):
            self.assertEqual(eye.jointly(.25,bad),eye.UNKNOWN)
            self.assertEqual(eye.jointly(bad,.25),eye.UNKNOWN)

    def test_depth_and_projected_corner_are_separate(self):
        first = dict(z=.1,uv=[60.,60.])
        last = dict(z=.11,uv=[65.,60.])
        track = dict(valid=True,forward=dict(uv=[5,0]),cycle_hd=.1)
        def measure(t,b=last):
            return eye.observe(first,b,t,np.array([1000.,1000.,50.,50.]),np.array([1.,0.,0.]),['a'*64,'b'*64])
        r = measure(track)
        self.assertAlmostEqual(r['values']['projected'],-.5)
        self.assertAlmostEqual(r['values']['depth'],-.65)
        for result in (measure(None),measure(track,None),measure(track,dict(last,uv=[110.,60.]))):
            self.assertEqual(set(result['states'].values()),{eye.UNKNOWN})
        with self.assertRaises(ValueError):
            measure(dict(track,cycle_hd=2.))

    def test_warning_specificity_and_lack_of_positives(self):
        s,rows = self.verify(motion,'03d3e5919f7d781cf5490036fec5a421181b6b892b723cae63c01ef4e8a38f32',
                             'ab934c1c436a3349173354d3079d84ebe864c86465deb564ac0e31a4ad8322d6')
        self.assertEqual(s['direction_only'],['projected'])
        self.assertFalse(s['warning_candidates'])
        r = s['sections']
        self.assertEqual(r['adjacent']['projected']['states'],dict(inward=4,outward=27,quiet=15))
        self.assertEqual(r['recovery']['projected']['correct'],68)
        v = r['all']['projected']
        self.assertEqual((v['correct'],v['total'],v['asymmetric']),(409,457,0))
        self.assertEqual(v['states']['unresolved'],48)
        for key in ('patch','drift'):
            self.assertEqual((v[key]['positive'],v[key]['false_alarm']),(0,153))
        self.assertEqual(r['all']['depth']['warnings'],162)
        rows['phase4_repeat_paired_v1/probe_3_0']['recovery_1']['adjacent']['states']['projected'] = 'quiet'
        with self.assertRaises(ValueError):
            motion.summarize(rows)

    def test_foreground_plane_is_a_scale_only(self):
        label = np.zeros((51,51),np.uint8)
        z = np.zeros_like(label,dtype=np.float32)
        p = np.array([0.,0.,.1])
        self.assertIsNone(sight.screen(label,z,p,100.))
        z[:] = .05
        self.assertIsNone(sight.screen(label,z,p,100.)['screen_mm'])
        z[:,35:] = .11
        self.assertAlmostEqual(sight.screen(label,z,p,100.)['screen_mm'],10.,places=5)
        self.assertIsNone(sight.screen(label,z,p+[.1,0.,0.],100.))
        z[:] = .10
        self.assertIsNone(sight.screen(label,z,p,100.)['screen_mm'])

    def test_right_outer_and_footprint_remain_hidden(self):
        s,rows = self.verify(sight,'1c79c33c2af93e27aa1b995e289d9544e213c327d386c216826a7df120216f9f',
                             '3dcc0065f0f184005d226637f24130410f23d3fcea7f07d6f6f466ae27d48df5')
        self.assertEqual((s['matched'],s['opportunities']),(32,[]))
        v = s['overall']
        self.assertEqual((v['images'],v['rays'],v['foreground']),(212,848,848))
        self.assertEqual((v['psm3']['outer_all_blocked'],v['psm3']['footprint_all_blocked']),(212,212))
        self.assertEqual([s['sections'][k]['images'] for k in sight.KINDS],[32,120,20,20,20])
        self.assertEqual(v['psm1']['possible'],212)
        rows[sight.SLOTS[0]]['second_park.npz']['psm1']['outer']['possible'] -= 1
        with self.assertRaises(ValueError):
            sight.summarize(rows)


if __name__=='__main__':
    unittest.main()
