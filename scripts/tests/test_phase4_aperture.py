"""Natural bank geometry, conservative relative-motion labels and sealed paired evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_aperture_state_screen as study
from phase4_aperture_state_screen import HOME,sha,read,eye,parent

direct = parent.eye
U = np.array([1.,0.,0.])
K = np.array([1000.,1000.,65.,35.])


def scene():
    rgb = np.full((70,130,3),[220,110,120],np.uint8)
    z = np.full((70,130),.100,np.float32)
    rgb[:,59:72] = 0
    z[:,59:72] = .120
    return (rgb,z),np.array([0.,0.,.1]),U,np.array([0.,1.,0.]),K,K[2:]


class Aperture(unittest.TestCase):
    def test_banks_must_surround_real_background(self):
        def count():
            return sum(s is not None for s in direct.observe(*args)['sections'])
        args = scene()
        rgb,z = args[0]
        self.assertEqual(count(),4)
        z[:,66] = .104
        self.assertEqual(count(),0)
        z[:,66] = np.nan
        self.assertEqual(count(),0)
        z[:,66] = .12
        rgb[:,66] = [220,110,120]
        self.assertEqual(count(),0)
        rgb[:,66] = [75,80,95]
        self.assertEqual(count(),0)
        rgb[:,66] = 0
        z[:,72] = 0.
        self.assertEqual(count(),0)

    def test_only_visible_skin_gets_thickness_correction(self):
        args = scene()
        rgb,z = args[0]
        z[:,72] = .0969
        self.assertFalse(any(direct.observe(*args)['sections']))
        self.assertTrue(all(eye.observe(*args,.25)['sections']))
        z[:,72] = .0965
        self.assertFalse(any(eye.observe(*args,.25)['sections']))
        z[:,72] = .0969
        rgb[:,72] = [155,61,79]
        self.assertFalse(any(eye.observe(*args,.25)['sections']))
        with self.assertRaises(ValueError):
            eye.observe(*args,np.nan)
        with self.assertRaises(ValueError):
            eye.observe(*args[:3],U,*args[4:],.25)

    def test_three_distinct_sections_required(self):
        a = direct.observe(*scene())
        b = deepcopy(a)
        b['sections'][0] = None
        self.assertAlmostEqual(direct.difference(a,b,U,K)['opening_mm'],0.)
        b['sections'][1] = b['sections'][2]
        self.assertIsNone(direct.difference(a,b,U,K)['opening_mm'])
        b['sections'][1] = None
        self.assertIsNone(direct.difference(a,b,U,K)['opening_mm'])

    def test_fresh_jaw_and_corner_obligatory(self):
        a = direct.observe(*scene())
        a['corner'] = dict(uv=[60.,60.],z=.1)
        track = dict(valid=True,forward=dict(uv=[0.,0.]),cycle_hd=0.)
        def result(t):
            return eye.measure(a,a,U,K,t,['a'*64,'b'*64])['state']
        self.assertEqual(result(track),'quiet')
        self.assertEqual(result(None),eye.UNKNOWN)
        self.assertEqual(result(dict(track,valid=False)),eye.UNKNOWN)
        with self.assertRaises(ValueError):
            result(dict(track,cycle_hd=1.6))
        with self.assertRaises(ValueError):
            eye.measure(a,a,U,K,track,['b'*64]*2)
        a['corner'] = None
        self.assertEqual(result(track),eye.UNKNOWN)

    def test_partial_motion_does_not_establish_full_grip(self):
        item = dict(corner_mm=0.,left_mm=-.16,right_mm=.17,opening_mm=.33,
                    levels=[0,1,2],scatter_mm=[.01]*3)
        self.assertEqual(eye.classify(item,0.),'opening')
        self.assertEqual(eye.classify(item,-.6),eye.UNKNOWN)
        self.assertEqual(eye.classify(dict(item,scatter_mm=[.16]*3),0.),eye.UNKNOWN)
        self.assertEqual(eye.classify(dict(item,levels=[0,1,1]),0.),eye.UNKNOWN)
        self.assertEqual(eye.classify(dict(item,corner_mm=-.3),-.4),'outward')
        self.assertEqual(eye.classify(dict(item,corner_mm=.3),.4),eye.UNKNOWN)
        inward = dict(item,corner_mm=.3,opening_mm=-.33,left_mm=.16,right_mm=-.17)
        self.assertEqual(eye.classify(inward,.4),'inward')
        self.assertEqual(study.challenges(inward,.4,'inward'),[eye.UNKNOWN]*5)
        self.assertEqual(study.label(dict(mm=.13,mad=.16),dict(mm=-.33,mad=.01)),eye.UNKNOWN)
        self.assertEqual(study.label(dict(mm=.12,mad=.01),dict(mm=-.33,mad=.01)),'opening')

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

    def test_scalar_proxies_cannot_license_control(self):
        s,_ = self.verify(parent,study.PIN,'7f7d546cd9d98b6933efcce732613972faa4000cb2c9182b098a98236747e311')
        self.assertEqual((s['histories'],s['references'],s['frames']),(52,41,216))
        self.assertFalse(s['eligible'] or s['intact_false'])
        third = s['sections']['third']
        self.assertEqual((third['measured'],third['total']),(36,39))
        self.assertEqual(third['methods']['corner']['false_veto'],21)
        for name in parent.METHODS[1:]:
            self.assertEqual(third['methods'][name]['false_veto'],36)

    def test_changes_and_losses_remain_visible(self):
        s,rows = self.verify(study,'79547dfb29f9d0ad67accf0a71839e02dcf04dc941225a113440b01b1b3a6982',
                            '7813b4d1d2cd4e24cba69759963c26bbbbaf5089a15d44934feb1640d7bf5b68')
        self.assertEqual((s['histories'],s['references'],s['frames']),(92,76,411))
        self.assertFalse(s['eligible'] or any(s['intact_false'].values()))
        groups = s['sections']
        self.assertEqual(groups['third']['distinct_pairs'],8)
        self.assertEqual((groups['third']['gained'],groups['third']['lost']),(12,0))
        self.assertEqual(groups['recovery']['skin']['states'],dict(inward=35,quiet=33))
        self.assertEqual(groups['third']['skin']['states'],dict(opening=90))
        self.assertEqual(groups['terminal']['skin']['abstain'],dict(opening=31))
        self.assertEqual(groups['occlusion']['skin']['states'],dict(unresolved=183))
        self.assertEqual(groups['adjacent']['skin']['abstain'],dict(outward=5,inward=2))
        self.assertEqual(groups['transfer']['gained'],9)
        for section in groups.values():
            self.assertEqual(section['skin']['accepted'],0)
            self.assertFalse(section['skin']['errors'])
        row = rows['phase4_repeat_paired_v1/probe_0_0']['observations']['third_post']
        row['net']['skin']['state'] = 'quiet'
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
