"""Keep failed surface reads and enforce the existing wall and registration decisions."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_third_face as study
from phase4_third_face import read,sha


class SameExposureSurface(unittest.TestCase):
    def test_fixed_calibration_and_support(self):
        m = dict(prefix=5,consistent=True,ranges=[.8,.7,3.9],rays=3000,sigma_mm=.03,disagreement_mm=.1)
        v = study.face_delta(m)
        self.assertAlmostEqual(v['delta_mm'],-.1-study.MATERIAL_MM)
        self.assertAlmostEqual(v['projection_mm'],-3.2)
        for changes in (dict(consistent=False),dict(ranges=[.8,.2,3.9]),dict(prefix=7),
                        dict(sigma_mm=.41),dict(ranges=[float('nan'),.7,3.9])):
            with self.assertRaises(ValueError):
                study.face_delta(dict(m,**changes))

    def test_missing_face_cannot_support_motion(self):
        rows = read(study.HOME/study.ID/'scores.json')
        bad = next(v for v in rows.values() if v and any('error' in t for t in v['face'].values()))
        bad['tests'][0]['distal'] = True
        with self.assertRaisesRegex(ValueError,'missing veto'):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'531b7f46800b9a47af0af9eb53fbbb4da1703d36d2a1c7d85e821aebff7e49de')
        self.assertEqual(sha(root/'lock.json'),'e6af83a30c97267ea028ef21621ba63a0f9421982d9a159599885c798927ecff')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['views'],report['supported'],report['invalid']),(80,74,84))
        self.assertEqual(report['methods']['distal']['lost'],27)
        self.assertEqual(report['methods']['joint']['lost'],28)
        self.assertFalse(any(v['eligible'] for v in report['methods'].values()))
        self.assertFalse(report['authority'])
