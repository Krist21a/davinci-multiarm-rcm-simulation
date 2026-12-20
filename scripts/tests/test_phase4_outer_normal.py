"""Tests for the causal outer-rim estimators and their sealed component screens."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_outer_consensus_screen as cross
import phase4_matched_outer_screen as paired
import phase4_outer_registration_screen as free
import phase4_outer_normal_screen as constrained
import phase4_normal_challenge as challenge
from phase4_outer_normal_screen import optics,ROOT,HOME,read,sha,reader

STUDIES = {
    cross:'3c641b958b026ddfa4ad3dbcd0ae51807f2c479e711b87d537c7356b61a7973f',
    paired:'a64f24226704cc4284dc99f002da26c4e10a94b3d8748307efebfb85c57dcf4e',
    free:'231255ad68568ef0e79b589004ba7ffeb62431d9512aec396d8df303f09093b2',
    constrained:'ccaa5560c18b60e14be648e11f1778761344db41928470c3cfc7caa42d614610',
    challenge:'28852f27e820827b6e8952eeb9b8e955791fa64eb981c7df4a3735e15758d576',
}


def synthetic(dx=.05,dz=.012):
    y,x = np.indices((15,15))
    mask = np.ones_like(x,dtype=bool)
    points = np.stack((x,y,100.+np.zeros_like(x)),axis=-1)
    normals = np.zeros_like(points)
    normals[::2,:,0] = 1.
    normals[1::2,:,2] = 1.
    def patch_at(q):
        return dict(origin=np.zeros(2),planes=[(None,None,mask.copy(),q,normals.copy())])
    return patch_at(points),patch_at(points+[dx,0.,dz])


class OpticalTests(unittest.TestCase):
    def test_common_support_and_identifiability(self):
        a,b = synthetic()
        def shift():
            return optics.normal_flow(a,b,[7.,7.],48,[1.,0.,0.],'transverse_depth')
        np.testing.assert_allclose(shift()['mm'],[.05,0.,.012],atol=1.e-9)
        b['planes'][0][2][::2] = False
        self.assertIsNone(shift())
        a,b = synthetic()
        a['planes'][0][2][:] = False
        self.assertIsNone(shift())
        a,b = synthetic(.9)
        self.assertIsNone(shift())
        with self.assertRaises(ValueError):
            optics.normal_flow(a,b,[7.,7.],48,[.5,0.,0.],'transverse')

    def test_foreground_and_depth_are_indispensable(self):
        a,b = synthetic()
        p = np.array([0.,0.,.1])
        with (patch.object(optics.fit,'patch',side_effect=[a,b]),
              patch.object(optics.local,'lift',return_value=None)):
            self.assertIsNone(optics.transfer((),(),p,64,'transverse',[1.,0.,0.]))
        self.assertIsNone(optics.transfer(None,None,np.zeros(3),96,'transverse',[1.,0.,0.]))

    def test_reverse_consistency_and_pixel_bound(self):
        p = np.array([0.,0.,.1])
        def replay(forward,reverse):
            with (patch.object(optics.fit,'patch',return_value={}),
                  patch.object(optics,'normal_flow',side_effect=[
                      dict(mm=[forward,0.,0.]),dict(mm=[reverse,0.,0.])]),
                  patch.object(optics.local,'lift',return_value=p+np.array([.001*forward,0,0]))):
                return optics.transfer((),(),p,64,'transverse',[1.,0.,0.])
        self.assertIsNone(replay(.2,.2))
        self.assertIsNone(replay(.06,.055))
        self.assertLess(replay(.05,-.05)['cycle_px'],1.e-7)

    def test_typed_surface_gradients_reproduce_existing_scale(self):
        img = np.zeros((420,460,3),np.uint8)
        depth = np.ones(img.shape[:2],np.float32)
        img[110:310,112:250] = [218,108,124]
        depth[260,270] = 0.
        q = np.array([200.,200.])
        self.assertTrue(np.any(reader.gradients((img,depth),q,64)))
        np.testing.assert_array_equal(reader.gradients((img,depth),q,64),
                                      reader.local.features((img,depth),q,'stock'))
        self.assertIsNone(reader.gradients((img,depth),[2.,2.],96))


def report_challenge(data):
    baseline = read(HOME/challenge.closed.ID/'scores.json')
    schedule = {g:{n:[(v['tag'],v['tick']) for v in seq] for n,seq in slots.items()}
                for g,slots in baseline.items()}
    with patch.object(challenge.closed,'schedule',return_value=schedule):
        return challenge.summarize(data['rows'],data['erased'])


class RecordTests(unittest.TestCase):
    def test_all_five_paired_studies(self):
        for module,digest in STUDIES.items():
            folder = HOME/module.ID
            self.assertEqual(sha(folder/'summary.json'),digest)
            self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
            for path,source in read(folder/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/path),source)
            data = read(folder/'scores.json')
            s = (report_challenge(data) if module==challenge else
                 module.summarize(data))
            self.assertEqual(dict(s,lock=sha(folder/'lock.json'),scores=sha(folder/'scores.json')),
                             read(folder/'summary.json'))
            self.assertFalse(s['authority'] or s['qualification'])
        self.assertEqual((s['motion']['adverse'],s['closed']['adverse'],s['erased']),(30,24,36))
        self.assertEqual((s['closed']['correct'],s['motion']['correct']),(0,0))

    def test_no_approval_from_one_method_or_duplicate_exposure(self):
        rows = read(HOME/constrained.ID/'scores.json')
        self.assertEqual([v['joint'] for v in constrained.summarize(rows)['groups'].values()],[6,6])
        bad = deepcopy(rows)
        del bad[optics.MODES[-1]]
        with self.assertRaises(ValueError):
            constrained.summarize(bad)
        for k in ('cycle_px','cycle_mm'):
            bad = deepcopy(rows)
            bad[optics.MODES[0]]['probe_2_0'][0]['estimate']['stations'][0]['tests'][0][k] = 2.
            with self.assertRaises(ValueError):
                constrained.summarize(bad)
        seq = rows[optics.MODES[1]]['probe_2_0']
        seq[0]['images'] = seq[1]['images']
        with self.assertRaises(ValueError):
            constrained.summarize(rows)

    def test_erasure_invalidates_component_result(self):
        data = read(HOME/challenge.ID/'scores.json')
        data['erased'][0]['measured'] = True
        self.assertFalse(report_challenge(data)['screen'])
        data['erased'].pop()
        with self.assertRaises(ValueError):
            report_challenge(data)
