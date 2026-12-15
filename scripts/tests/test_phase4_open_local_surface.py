"""The central optical support must be measured in addition to both lateral fields."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_open_local_surface_replay as study
from phase4_open_local_surface_replay import camera, trial, fit, read, sha, HOME

sensor = fit.sensor


class VisibleLocalRays(unittest.TestCase):
    def setUp(self):
        self.x,self.y = np.meshgrid(np.linspace(-4.2,4.2,180),np.linspace(-1.5,1.5,64))
        self.valid = (self.x<-.87)|(self.x>.26)
        self.z = .004*self.x**2-.007*self.y**2+.006*self.x*self.y+.008*self.x

    def test_masked_tool_depth_does_not_pull_surface(self):
        for shift in (-.07,.14):
            measured = np.where(self.valid,self.z+shift,500.)
            h,info = sensor.fit(self.x,self.y,self.valid,measured)
            self.assertAlmostEqual(h,shift,places=10)
            self.assertLess(info['close'][0],info['close'][1])
            self.assertGreaterEqual(sum(info['close']),240)
            self.assertLess(max(info['local_scatter_mm']),1.e-10)

    def test_close_in_depth_must_exist_on_both_sides(self):
        for valid in [(self.x<-1.2)|(self.x>.26),(self.x<-.87)|(self.x>1.2)]:
            sensor.broad.fit(self.x,self.y,valid,self.z)
            with self.assertRaises(ValueError):
                sensor.fit(self.x,self.y,valid,self.z)

    def test_inner_pixels_only_or_excessive_central_scatter_fail(self):
        with self.assertRaises(ValueError):
            sensor.fit(self.x,self.y,self.valid & (abs(self.x)<2.),self.z)
        noisy = np.random.default_rng(31).normal(0.,2.,self.z.shape)
        with self.assertRaises(ValueError):
            sensor.fit(self.x,self.y,self.valid,np.where(abs(self.x)<1.15,noisy,self.z))

    def test_model_and_earlier_failures_remain_frozen(self):
        self.assertEqual(fit.registration(),read(HOME/'start.json'))
        self.assertEqual(sha(HOME/'fit.json'),camera.PIN)
        self.assertEqual(read(HOME/'fit.json')['start'],sha(HOME/'start.json'))
        self.assertLess(read(HOME/'fit.json')['worst_mm'],.05)
        self.assertEqual(camera.calibration()[0],study.prior.camera.calibration()[0])
        with patch.object(camera,'PIN','f'*64), self.assertRaises(ValueError):
            camera.calibration()


class LocalTransfer(unittest.TestCase):
    def test_preserve_both_first_bite_refusals_and_all_blocked_frames(self):
        archived = HOME.parent/'phase4_open_local_surface_transfer_v1'
        report = read(archived/'summary.json')
        self.assertEqual(sha(archived/'summary.json'),'2906901306ea9c8b6065499e4d361ae9d4693ea33860092fea8d370547a2da54')
        self.assertFalse(report['passed'] or report['online'] or report['qualification'] or report['closure_authority'])
        self.assertEqual(report['digests'],280)
        self.assertEqual(sha(archived/'scores.json'),report['scores'])
        self.assertEqual(sha(archived/'lock.json'),report['lock'])
        self.assertEqual(sha(archived/'start.json'),read(archived/'lock.json')['start'])
        self.assertEqual(read(archived/'start.json')['sources'],study.sources())
        self.assertEqual(read(archived/'start.json')['previous'],read(fit.FAILED/'start.json'))
        groups = read(archived/'scores.json')
        for name,items in groups.items():
            self.assertEqual(report['groups'][name],trial.summary(items,32 if name==trial.prior.off else 128))
        rows = sum(groups.values(),[])
        missing = [x for x in rows if not x['observed']]
        self.assertEqual([x['station'] for x in missing],[3,5,7,9]*2)
        self.assertEqual(len({x['slot'] for x in missing}),2)
        self.assertTrue(all(x['observed']==x['passed'] for x in rows))
        self.assertEqual(report['contrast'],trial.contrast(rows))
        self.assertEqual([x['correct'] for x in report['contrast'].values()],[31,31])


if __name__=='__main__':
    unittest.main()
