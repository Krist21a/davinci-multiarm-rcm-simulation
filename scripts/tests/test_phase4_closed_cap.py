"""No control. Check orthogonal end contours, fit provenance and six archived groups."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_closed_cap_replay as replay
from phase4_closed_cap_replay import fit, read, sha, HOME
from phase4_closed_cap_fit import sensor


class EndContour(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((100,1000,3),np.uint8)
        self.z = np.full(self.rgb.shape[:2],.125,np.float32)
        self.valid = np.ones_like(self.z,bool)
        self.sections = np.array([[0.,0.,60.,0.,0.]])
        self.tip = np.array([0.,0.,125.])
        self.rgb[44:62,951:970] = [80,91,104]

    def boundary(self):
        return sensor.boundary((self.rgb,self.z,self.valid),self.sections,self.tip)

    def test_last_supported_pixel_and_half_pixel_centre(self):
        self.rgb[60:62,956] = 0
        observed = self.boundary()
        np.testing.assert_array_equal(observed[:,0],np.arange(951,970))
        self.assertEqual(observed[5,1],59.5)
        self.assertTrue(np.all(np.delete(observed[:,1],5)==61.5))

    def test_missing_metal_and_unreliable_depth_are_rejected(self):
        for array,index,value in [(self.rgb,(59,962),0),(self.valid,(60,954),False),
                                  (self.z,(61,953),np.nan),(self.z,(59,954),.17),
                                  (self.rgb,(62,963),[80,91,104])]:
            original = array[index].copy()
            array[index] = value
            with self.assertRaises(ValueError):
                self.boundary()
            array[index] = original

    def test_image_ray_and_unbroken_columns(self):
        tip = np.array([-.2,12.,125.])
        x = np.arange(955,974)
        y = 719.5-(tip[1]-.38)*sensor.FOCAL/tip[2]
        xy = np.column_stack([x,np.full(19,y)])
        design,h = sensor.features(xy,tip)
        self.assertEqual(design.shape,(19,7))
        np.testing.assert_allclose(h,.38)
        self.assertTrue(np.all(np.diff(design[:,1])>0))
        xy[2,0] = xy[1,0]
        with self.assertRaises(ValueError):
            sensor.features(xy,tip)
        with self.assertRaises(ValueError):
            sensor.features(xy[:18],tip)

    def test_original_refusal_latches_before_observing_the_end(self):
        with patch.object(sensor.original,'tool',side_effect=ValueError), \
                patch.object(sensor,'boundary',side_effect=AssertionError),self.assertRaises(ValueError):
            sensor.tool(None,None,None,None,None)

    def test_checked_two_way_fit_includes_every_shutter(self):
        result = read(HOME/'fit.json')
        self.assertEqual(sha(HOME/'fit.json'),replay.camera.PIN)
        self.assertEqual(read(HOME/'start.json'),fit.registration())
        self.assertEqual(sha(HOME/'start.json'),result['start'])
        self.assertEqual(replay.camera.calibration(),result['coefficients'])
        self.assertEqual(len(result['coefficients']),7)
        self.assertEqual(list(result['checks']),['fit_0','fit_1'])
        for items in result['checks'].values():
            self.assertEqual([x['key'] for x in items],fit.prior.FRAMES)
            self.assertTrue(all(x['observed'] and x['ok'] and x['error_mm']<.05 for x in items))


class ContourHistory(unittest.TestCase):
    def test_rejected_shutter_and_all_blocked_frames_are_kept(self):
        home = HOME/'replay'
        self.assertEqual(sha(home/'summary.json'),'418957571466ea4a67c7a29adb817858b4d887cd4183923d33de5842d241424b')
        summary = read(home/'summary.json')
        self.assertEqual(summary['digests'],219)
        self.assertFalse(summary['passed'])
        self.assertEqual(sha(home/'scores.json'),summary['scores'])
        scores = read(home/'scores.json')
        self.assertEqual(sum(len(v) for v in scores.values()),224)
        for k,v in scores.items():
            self.assertEqual(replay.prior.summary(v,64 if k==replay.prior.off else 32),summary['groups'][k])
        rejected = [(x['slot'],x['key']) for v in scores.values() for x in v if not x['bound']]
        self.assertEqual(rejected,[('view_1',k) for k in replay.prior.FRAMES[3:]])
        self.assertTrue(all(x['correct'] and x['cap']['columns']==19 and
                            max(x[k+'_mm'] for k in ('tip','vector','target'))<.05
                            for v in scores.values() for x in v if x['bound']))


class SupportedEnd(unittest.TestCase):
    def setUp(self):
        import phase4_closed_arc as arc
        self.arc = arc
        self.tip = np.array([(959.5-1248.)*130./sensor.FOCAL,11.,130.])
        self.rows = np.array([[1238.5,1256.5,467.,130.,18.],[1237.5,1256.5,466.,130.,19.],
                              [1236.5,1257.5,465.,130.,21.],[1235.5,1258.5,464.,130.,23.]])

    def test_first_covered_section_constrains_the_window(self):
        self.assertEqual(self.arc.centre(self.rows,self.tip),1247)
        self.rows[1,4] = 18.
        self.assertEqual(self.arc.centre(self.rows,self.tip),1248)
        self.rows[2:,4] -= 1.
        with self.assertRaises(ValueError):
            self.arc.centre(self.rows,self.tip)

    def test_no_large_shift_or_synthetic_section(self):
        for i in (0,1):
            rows = self.rows.copy()
            if i==0:
                rows[:,:2] -= 2.
            else:
                rows[1,2] -= 1.
            with self.assertRaises(ValueError):
                self.arc.centre(rows,self.tip)

    def test_no_retry_when_selected_pixels_are_invalid(self):
        rgb = np.zeros((480,1300,3),np.uint8)
        rgb[448:469,1238:1257] = [80,91,104]
        z = np.full(rgb.shape[:2],.13,np.float32)
        valid = np.ones_like(z,bool)
        points = self.arc.boundary((rgb,z,valid),self.rows,self.tip)
        np.testing.assert_array_equal(points[:,0],np.arange(1238,1257))
        valid[467,1238] = False
        with self.assertRaises(ValueError):
            self.arc.boundary((rgb,z,valid),self.rows,self.tip)


class SupportedTransfer(unittest.TestCase):
    def test_joint_lock_and_all_six_groups(self):
        import phase4_closed_arc_replay as study
        home = study.HOME/'replay'
        self.assertEqual(sha(home/'summary.json'),'c4c87d0a341f1b8118fe205ab025af9cb5f9c5e7eb1681e1c332988937248f02')
        s = read(home/'summary.json')
        start = read(home/'start.json')
        self.assertEqual(start['sources'],study.sources())
        self.assertEqual(start['previous'],read(HOME/'replay'/'start.json'))
        for k in ('lock','scores'):
            self.assertEqual(sha(home/(k+'.json')),s[k])
        lock = read(home/'lock.json')
        self.assertEqual(sha(home/'start.json'),lock['start'])
        self.assertEqual(sha(home/'initial'/'lock.json'),lock['initial'])
        self.assertEqual(sha(home/'initial'/'start.json'),read(home/'initial'/'lock.json')['start'])
        self.assertTrue(s['passed'])
        self.assertFalse(any(s[k] for k in ('online','qualification','closure_authority','new_families')))
        self.assertEqual(s['digests'],224)
        scores = read(home/'scores.json')
        self.assertEqual(list(scores),[*study.history.INITIAL,*start['studies']])
        for name,rows in scores.items():
            n = 64 if name==study.prior.off else 32
            self.assertEqual(study.prior.summary(rows,n),s['groups'][name])
            for row in rows:
                self.assertTrue(row['correct'] and row['bound'] and row['ms']<=200.)
                self.assertEqual(row['cap']['columns'],19)
                self.assertLess(row['cap']['rms_px'],.60)
                self.assertLess(max(row[k+'_mm'] for k in ('tip','target','vector')),.05)

    def test_no_drop_or_rewrite_of_the_failed_entries(self):
        import phase4_closed_arc_replay as study
        entries = read(study.HOME/'replay'/'scores.json')
        old = read(HOME/'replay'/'scores.json')
        for name,items in old.items():
            for x,y in zip(items,entries[name],strict=True):
                self.assertEqual((x['slot'],x['key'],x['prefix']),(y['slot'],y['key'],y['prefix']))
                if x['correct']:
                    self.assertEqual(x['target_mm'],y['target_mm'])


if __name__=='__main__':
    unittest.main()
