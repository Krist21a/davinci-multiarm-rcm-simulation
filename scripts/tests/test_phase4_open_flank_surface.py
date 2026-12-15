"""Extended patches must support the same inner measurements and current diagonal."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_open_flank_surface_replay as replay
from phase4_open_flank_surface_replay import HOME, read, sha, fit, trial, camera

sensor = fit.sensor


class ExtendedPatches(unittest.TestCase):
    def setUp(self):
        self.x,self.y = np.meshgrid(np.linspace(-4.2,4.2,180),np.linspace(-1.5,1.5,64))
        self.visible = abs(self.x)>=1.15
        self.curved = self.x*.009+self.y*.024+self.x*self.y*.005+.003*self.x**2-.012*self.y**2

    def test_expand_without_double_counting_pixels(self):
        for h in (-.18,.07):
            d = np.where(self.visible,self.curved+h,50.)
            z,q = sensor.fit(self.x,self.y,self.visible,d)
            self.assertAlmostEqual(z,h,places=10)
            self.assertGreaterEqual(min(q['inner']['support']),500)
            self.assertGreaterEqual(min(q['support']),1250)
            counted = (abs(self.x)>=1.15)&(abs(self.x)<4.10)&(abs(self.y)<1.45)
            self.assertEqual(sum(q['support']),counted.sum())
            self.assertLess(max(q['scatter_mm']),1.e-10)

    def test_outer_support_cannot_replace_obscured_inner_flank(self):
        visible = self.visible & ~((self.x>1.15)&(self.x<1.48)&(abs(self.y)<1.05))
        with self.assertRaises(ValueError):
            sensor.fit(self.x,self.y,visible,self.curved)

    def test_no_fallback_when_outer_flank_is_missing_or_noisy(self):
        with self.assertRaises(ValueError):
            sensor.fit(self.x,self.y,self.visible & (self.x<2.9),self.curved)
        noisy = self.curved+(self.x>2.9)*np.random.default_rng(721).normal(0.,1.,self.x.shape)
        with self.assertRaises(ValueError):
            sensor.fit(self.x,self.y,self.visible,noisy)

    def test_registration_and_fixed_intercept(self):
        self.assertEqual(read(HOME/'start.json'),fit.registration())
        self.assertEqual(read(HOME/'fit.json')['start'],sha(HOME/'start.json'))
        self.assertEqual(sha(HOME/'fit.json'),camera.PIN)
        fixed,bias = camera.calibration()
        self.assertEqual(fixed,trial.camera.calibration()[0])
        self.assertAlmostEqual(bias,read(HOME/'fit.json')['bias_mm'])
        self.assertLess(read(HOME/'fit.json')['worst_mm'],.05)
        with patch.object(camera,'PIN','f'*64), self.assertRaises(ValueError):
            camera.calibration()


class HistoricalTransfers(unittest.TestCase):
    def test_recovery_and_unchanged_off_axis_lock(self):
        recovery = read(fit.FAILED/'recovery.json')
        self.assertEqual(recovery,fit.recovery.correction())
        lock = read(fit.FAILED/'lock.json')
        self.assertEqual(sha(fit.FAILED/'recovery.json'),lock['recovery'])
        self.assertEqual(recovery['initial']['off_axis.json'],lock['files']['off_axis'])
        self.assertEqual(recovery['initial']['start.json'],lock['start'])

    def test_both_attempts_fail_despite_separable_axial_distances(self):
        for root,digest,needed in [(fit.FAILED,'e523047946b8ca69fa1c2b87a15906d22adf779de4f8e0a5e8bf1cdb698b1118',500),
                (HOME.parent/'phase4_open_flank_surface_transfer_v1','529d1d25a259304fb52d5e8515498a78e7c33b51bda6baebf4533cace66b4981',1250)]:
            report = read(root/'summary.json')
            self.assertEqual(sha(root/'summary.json'),digest)
            self.assertFalse(report['passed'] or report['online'] or report['closure_authority']
                             or report['qualification'] or report['new_families'])
            self.assertEqual(sha(root/'lock.json'),report['lock'])
            self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
            self.assertEqual(sha(root/'scores.json'),report['scores'])
            self.assertEqual(report['digests'],288)
            groups = read(root/'scores.json')
            self.assertEqual(list(groups),trial.NAMES)
            for name,items in groups.items():
                self.assertEqual(report['groups'][name],trial.summary(items,32 if name==trial.prior.off else 128))
            rows = sum(groups.values(),[])
            self.assertEqual(report['contrast'],trial.contrast(rows))
            self.assertEqual(sum(x['passed'] for x in rows),285)
            self.assertTrue(all(v['correct']==32 for v in report['contrast'].values()))
            self.assertTrue(all(min(x['support'])>=needed and x['ms']<=200. and x['correct'] for x in rows))
            for x in rows:
                self.assertEqual(x['passed'],max(x['errors_mm'].values())<.05)
                self.assertLess(x['errors_mm']['axial'],.05)
            self.assertTrue(any(x['measured_residual_mm']>=.05 for x in rows))
            self.assertTrue(all(x['actual_residual_mm']<.05 for x in rows))

    def test_same_inputs_before_wider_sampling(self):
        root = HOME.parent/'phase4_open_flank_surface_transfer_v1'
        start = read(root/'start.json')
        self.assertEqual(start['previous'],read(fit.FAILED/'start.json'))
        self.assertEqual(start['sources'],replay.sources())


if __name__=='__main__':
    unittest.main()
