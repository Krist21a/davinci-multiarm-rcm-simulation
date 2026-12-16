"""Test ray support, optical correspondence, direct-shutter timing and refusals."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/folder) for folder in ('tests','task','analysis','vision')]
import phase4_window_audit as audit
import phase4_work_window_replay as study
import test_phase4_pipeline_work as earlier
from phase4_window_audit import trial,read,sha,window


def fixture():
    previous = earlier.fixture()
    current = deepcopy(previous)
    for slot in current:
        for i,before in enumerate(previous[slot]['measurements']):
            shot = current[slot]['measurements'][i]
            shot['pixels'] = 'new'+before['pixels']
            before['host_ns']['total'] += 1_000_000
            before['host_ns']['capture'] += 1_000_000
            shot['pair'] = dict(serial=i+1,control=before['pixels'],guard=before['guard']['ordinary']['digest'],
                                camera=True,rays=dict(common=150,rgb=.999,valid=.9999,within_10um=.999,
                                                       depth_max_mm=0.,color_max=0,depth_mean_mm=0.))
    return current,previous


class OpticalWindow(unittest.TestCase):
    def test_physical_rays_and_principal_point(self):
        p = read(trial.SPEC)
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(p['work_size'],list(window.SHAPE[::-1]))
        self.assertEqual(p['angle_rad'],window.ANGLE)
        self.assertIn('angle='+str(p['angle_rad']),trial.build.LUA.read_text('ascii'))
        self.assertEqual(window.ORIGIN,(176,384))
        focal = 1152/(2*math.tan(.5*window.ANGLE))
        self.assertAlmostEqual(focal,1920/(2*math.tan(math.radians(18))))
        for y,x in ((0,0),(100,440),(1087,1151)):
            old = np.array([959.5-(x+384),719.5-(y+176)])/window.FOCAL
            cur = np.array([575.5-x,543.5-y])/focal
            np.testing.assert_allclose(cur,old,rtol=0.,atol=1.e-15)

    def test_never_read_outside_captured_rays(self):
        raw = np.arange(1088*1152,dtype=np.int32).reshape(window.SHAPE)
        raw.flags.writeable = False
        view = window.Window(raw)
        np.testing.assert_array_equal(view[176:179,384:389],raw[:3,:5])
        np.testing.assert_array_equal(view[np.array([176,1263]),np.array([384,1535])],[0,raw.size-1])
        for indices in [(176,383),(175,385),(1264,385),(188,1536),(-1,-1),(slice(172,300),405),
                        (slice(None),405),(176,np.array([389,1536])),(176,np.array([389.2]))]:
            with self.subTest(indices=indices),self.assertRaises(IndexError):
                view[indices]

    def test_depth_noise_same_rays_once(self):
        a,b = np.random.default_rng(900),np.random.default_rng(900)
        draw = trial.Noise(a)
        np.testing.assert_array_equal(draw.standard_normal(window.SHAPE,np.float32),
                                      b.standard_normal(window.FULL,dtype=np.float32)[window.REGION])
        self.assertEqual(a.bit_generator.state,b.bit_generator.state)
        with self.assertRaises(ValueError):
            draw.standard_normal(window.SHAPE,np.float32)

    def test_known_work_images_and_twenty_refusals(self):
        path = trial.WINDOW
        summary = read(path/'summary.json')
        rows = read(path/'scores.json')
        self.assertEqual(sha(path/'summary.json'),read(trial.SPEC)['replay'])
        self.assertEqual(sha(path/'scores.json'),summary['scores'])
        self.assertEqual(sha(path/'lock.json'),summary['lock'])
        self.assertEqual(sha(path/'start.json'),read(path/'lock.json')['start'])
        for name,pin in read(path/'start.json')['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(study.summarize(rows),{k:v for k,v in summary.items() if k not in ('scores','lock')})
        self.assertTrue(summary['passed'])
        self.assertEqual((summary['matched'],summary['accepted'],summary['false_accepts']),(68,48,0))
        for row in rows:
            self.assertEqual(row['prior_accepted'],row['accepted'])
        rows[0]['match'] = False
        self.assertFalse(study.summarize(rows)['passed'])

    def test_paired_geometry_does_not_excuse_clocks_or_vetoes(self):
        current,baseline = fixture()
        self.assertTrue(audit.summarize(current,baseline)['passed'])
        for key,limit in (('valid',.99989),('rgb',.99899),('within_10um',.99899)):
            bad = deepcopy(current)
            bad['view_7']['measurements'][7]['pair']['rays'][key] = limit
            self.assertFalse(audit.summarize(bad,baseline)['passed'])
        bad = deepcopy(current)
        bad['view_5']['measurements'][1]['verified'] = False
        self.assertFalse(audit.summarize(bad,baseline)['passed'])
        bad = deepcopy(current)
        bad['view_5']['support']['psm3']['min_deep_nodes'] = 1
        self.assertFalse(audit.summarize(bad,baseline)['passed'])
        bad = deepcopy(current)
        ns = bad['view_5']['measurements'][0]['host_ns']
        ns['capture'] += 1
        ns['total'] += 1
        bad['view_5']['rows'][0]['horizons']['lag'] = 3
        self.assertFalse(audit.summarize(bad,baseline)['passed'])
        same = deepcopy(baseline)
        for slot in same.values():
            for frame in slot['measurements']:
                frame['host_ns']['total'] = 100_000_000
                frame['host_ns']['capture'] -= 1_000_000
        self.assertFalse(audit.summarize(current,same)['passed'])


if __name__ == '__main__':
    unittest.main()
