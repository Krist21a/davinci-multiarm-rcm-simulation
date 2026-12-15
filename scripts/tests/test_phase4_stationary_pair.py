"""Check pairing, optics, geometric uncertainty and complete historical denominators."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_stationary_replay as study
from phase4_stationary_replay import HOME, sha, read, sensor


class PairedPixels(unittest.TestCase):
    def setUp(self):
        size = patch.dict(sensor.packets.VIEWS,work=(512,512,36))
        size.start()
        self.addCleanup(size.stop)
        a = np.full((512,512),.13,np.float32)
        delta = np.where(np.arange(512)[:,None]//8%2==0,.0007071,-.0007071).astype(np.float32)
        self.left = np.zeros((*a.shape,3),np.uint8),a,np.ones_like(a,bool)
        self.right = self.left[0].copy(),a+delta,self.left[2].copy()

    def test_symmetric_mean_no_side_information_or_mutation(self):
        saved = self.left[1].copy()
        result,stats = sensor.combine(self.left,self.right)
        swapped,_ = sensor.combine(self.right,self.left)
        self.assertEqual(stats['samples'],4096)
        self.assertAlmostEqual(stats['rms_mm'],.7071,places=4)
        np.testing.assert_array_equal(result[1],.5*(self.left[1]+self.right[1]))
        self.assertEqual(result[1].dtype,np.float32)
        self.assertFalse(np.shares_memory(result[1],self.left[1]))
        np.testing.assert_array_equal(result[1],swapped[1])
        np.testing.assert_array_equal(saved,self.left[1])

    def test_any_changed_color_or_mask_is_incompatible(self):
        self.right[0][2,17,2] = 1
        with self.assertRaisesRegex(sensor.Incompatible,'color'):
            sensor.combine(self.left,self.right)
        self.right[0][2,17,2] = 0
        self.right[1][50,99] = 0.
        self.right[2][50,99] = False
        with self.assertRaisesRegex(sensor.Incompatible,'validity'):
            sensor.combine(self.left,self.right)

    def test_duplicate_or_biased_depth_does_not_add_evidence(self):
        with self.assertRaisesRegex(sensor.Incompatible,'depth'):
            sensor.combine(self.left,self.left)
        self.right[1][:] += .0001
        with self.assertRaisesRegex(sensor.Incompatible,'depth'):
            sensor.combine(self.left,self.right)
        self.right[1][1,1] = np.nan
        with self.assertRaises(sensor.packets.InvalidExposure):
            sensor.combine(self.left,self.right)

    def test_rejected_pair_cannot_call_an_estimator(self):
        class Reader:
            def reset(self):
                pass
            def read(self,*args):
                raise AssertionError('called on incompatible pair')
        self.right[0][1,1,2] = 1
        rec = study.attempt(Reader(),[self.left,self.right])
        self.assertEqual(rec['issue'],'color')
        self.assertNotIn('result',rec)


    def test_censor_removes_far_disagreements_from_both_sides(self):
        import phase4_stationary_far as far
        a,b = self.left,self.right
        a[1][9,9],b[1][9,9] = .299,0.
        b[2][9,9] = False
        a[1][9,10],b[1][9,10] = .296,.297
        out,info = far.combine(a,b)
        self.assertEqual(info['removed'],2)
        self.assertEqual(info['discrepant'],1)
        self.assertGreater(info['nearest_m'],.295)
        self.assertFalse(out[2][9,9:11].any())
        np.testing.assert_array_equal(out[1][9,9:11],np.zeros(2))
        for x,y in zip(out,far.combine(b,a)[0],strict=True):
            np.testing.assert_array_equal(x,y)
        self.assertTrue(a[2][9,9])
        self.assertGreater(a[1][9,9],.295)

    def test_censor_preserves_strict_work_mask_and_pointwise_checks(self):
        import phase4_stationary_far as far
        a,b = self.left,self.right
        b[1][11,19] += .009
        with self.assertRaisesRegex(sensor.Incompatible,'depth'):
            far.combine(a,b)
        b[2][11,19],b[1][11,19] = False,0.
        for target in (.13,.174,far.FAR):
            a[1][11,19] = target
            with self.assertRaisesRegex(sensor.Incompatible,'validity'):
                far.combine(a,b)
        a[1][11,19] = .299
        b[0][11,19,0] = 1
        with self.assertRaisesRegex(sensor.Incompatible,'color'):
            far.combine(a,b)


class DiagnosticGeometry(unittest.TestCase):
    def test_strict_inside_and_closed_outside_boundary(self):
        self.assertEqual(sensor.interval(.024999,.025),'inside')
        self.assertEqual(sensor.interval(.025,.025),'unresolved')
        self.assertEqual(sensor.interval(.074999,.025),'unresolved')
        self.assertEqual(sensor.interval(.075,.025),'outside')
        self.assertEqual(sensor.interval(.05,0.),'outside')
        self.assertEqual(sensor.interval(None,0.),'unresolved')
        for d,r in [(-1.,0.),(None,-.05),(np.nan,0.),(.02,np.inf),(True,.025)]:
            with self.assertRaises(ValueError):
                sensor.interval(d,r)

    def test_state_includes_camera_tool_jaws_and_material(self):
        a = {k:np.zeros((3,2)) for k in ['cam_R','cam_t','nodes','q','grip','tcp','edges']}
        self.assertTrue(study.same_scene(a,a))
        for k in a:
            self.assertFalse(study.same_scene(a,dict(a,**{k:a[k]+1.e-7})))
        with self.assertRaises(ValueError):
            study.same_scene(a,{})

    def test_missed_and_wrong_comparisons_cannot_disappear(self):
        rows = [dict(physical_ok=True,first=dict(physical=[0.,0.,0.]),combined=dict(visual=[.04,0.,0.])),
                dict(physical_ok=True,first=dict(physical=[0.,0.,0.])),dict(physical_ok=False)]
        counts = study.positions(rows,'combined',0.)['counts']['0.075']
        self.assertEqual(counts['false_inside'],1)
        self.assertEqual(counts['unverified'],6)
        self.assertEqual(counts['missing'],6)
        self.assertEqual(counts['uncertain_outside'],6)
        self.assertEqual(sum(x for k,x in counts.items() if k!='missing'),18)


if __name__=='__main__':
    unittest.main()
