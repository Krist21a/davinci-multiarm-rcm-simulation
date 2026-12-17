"""Retain only measured WORK rays at the existing HD reader's focal length."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_pitch_hold as study
from test_phase4_post_hold import verified


class PitchHoldTest(unittest.TestCase):
    def test_pitch(self):
        self.assertEqual(study.SHAPE,(320,352))
        self.assertEqual(study.worker.K,(study.FOCUS,study.FOCUS,175.5,159.5))
        for n,c in zip(study.work.SHAPE,study.SHAPE,strict=True):
            index = study.axis(n,c)
            self.assertLessEqual(c*study.SCALE,n)
            self.assertGreater((c+32)*study.SCALE,n)
            exact = ((np.arange(c)-(c-1)/2)*study.work.FOCAL/study.FOCUS+(n-1)/2)
            self.assertTrue(np.array_equal(np.rint(exact),index))
            with self.assertRaises(ValueError):
                study.axis(n,c-32)

    def test_wire(self):
        z = np.full(study.SHAPE,.10,np.float32)
        z[11,12] = 0.
        rgb = np.zeros((*study.SHAPE,3),np.uint8)
        rgb[11,12] = [120,7,95]
        stream = BytesIO()
        with patch.multiple(study.io,RGB=rgb.shape,DEPTH=z.shape):
            for ratio in (1.,.99):
                study.io.send(stream,study.FOCUS*ratio,[(rgb,z),(rgb,z)])
        stream.seek(0)
        for a,b in study.worker.receive(stream):
            self.assertTrue(np.array_equal(a,rgb) and np.array_equal(b,z))
        with self.assertRaises(ValueError):
            study.worker.receive(stream)
        self.assertIsNone(study.worker.receive(BytesIO(b'X')))

    def test_archive(self):
        rows,r = verified(self,study,'dee037b5452c8af1d10a0483f37eebf2de57c1701d158d41872eedc71910d68a')
        self.assertFalse(r['passed'])
        for role,n in [('reference',16),('uncut',12),('post',8)]:
            self.assertEqual(r[role]['actions']['in_band'],n)
            self.assertEqual(r[role]['same_action'],n)
            self.assertEqual(r['used'][role],{'[1, 22]':0,'[1, 14]':n,'[9, 22]':0})
            self.assertLess(r[role]['max_ms'],200.)
            for i,record in enumerate(rows.values()):
                if role not in record:
                    continue
                sample = record[role]
                if role!='reference' and i%4==1:
                    self.assertEqual(sample['action'],'missing')
                    self.assertIsNone(sample['physical'])
                else:
                    self.assertTrue(sample['physical']['agrees'])
                    self.assertLess(abs(sample['physical']['error_mm']),.061)


if __name__=='__main__':
    unittest.main()
