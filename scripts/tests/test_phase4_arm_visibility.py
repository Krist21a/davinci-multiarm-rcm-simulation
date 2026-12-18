"""Visibility evidence cannot cross shutters or promote dropout to an observed grip."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_arm_visibility as study
from phase4_arm_visibility import read,sha


class ArmVisibility(unittest.TestCase):
    def test_raw_channels(self):
        rgb = np.array([[[220,105,120],[120,121,140],[220,105,120],[120,121,140]]],np.uint8)
        z = np.array([[.12,.12,.12,np.nan]],np.float32)
        rec,label,depth = study.optical(rgb,z,np.array([[True,True,False,True]]))
        self.assertEqual((rec['face'],rec['metal'],rec['usable']),(1,1,2))
        self.assertEqual(label.tolist(),[[1,2,0,0]])
        self.assertEqual(depth[0,2:].tolist(),[0.,0.])
        with self.assertRaisesRegex(ValueError,'invalid image'):
            study.optical(rgb,z,np.ones((1,4),np.int32))

    def test_native_rays_depth_and_crop(self):
        label = np.zeros((25,29),np.uint8)
        label[9,8] = 2
        z = np.full(label.shape,.120)
        p = np.array([.0006,.0003,.120])
        def status():
            return study.patch(label,z,p,1200.,2)
        self.assertEqual(status(),'possible')
        z[:,:] = .110
        self.assertEqual(status(),'blocked')
        z[:,:] = 0.
        self.assertEqual(status(),'sparse')
        z[:,:] = .130
        self.assertEqual(status(),'other')
        p[0] = .001
        self.assertEqual(status(),'crop')
        p[2] = -.1
        with self.assertRaisesRegex(ValueError,'invalid projection'):
            status()

    def test_distinct_sides_and_times(self):
        def sample(n,jaw):
            return dict(outer=study.count(['possible']*n+['other']*(4-n)),
                        interior=study.count(['possible']*4),
                        footprint=study.count(['possible' if jaw else 'blocked']))
        a,b = sample(3,True),sample(2,True)
        c = sample(4,False)
        self.assertFalse(study.possible(c))
        stats = study.stats([dict(psm1=a,psm3=b),dict(psm1=c,psm3=a)])
        self.assertEqual([stats[arm]['possible'] for arm in study.ARMS],[1,1])
        self.assertEqual(stats['both'],0)
        with self.assertRaisesRegex(ValueError,'incomplete population'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'bb40f6cebbe3d2f8fc6a071565168de3c6e769936532b3dcb5cfdea0610aba19')
        self.assertEqual(sha(root/'lock.json'),'49207642c96cd9cdfc3aaba1e8839c68d4e2b3ac77d768e87a75e7102d715976')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['overall']['images'],report['overall']['both']),(32,0))
        self.assertEqual(report['overall']['psm1']['possible'],32)
        right = report['overall']['psm3']
        self.assertEqual([right[k] for k in ('outer_all_blocked','footprint_all_blocked','interior')],[32]*3)
        self.assertEqual((right['possible'],right['metal'],right['outer_cropped']),(0,0,0))
        self.assertFalse(report['authority'] or report['slip_measurement'] or report['qualification'])
