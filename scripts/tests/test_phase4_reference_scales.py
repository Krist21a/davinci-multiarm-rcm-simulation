"""Calibrated detector outputs must be compared on the same captured rays."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np

scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(scripts.parent)]+[str(scripts/p) for p in ('learn','analysis','task','tests','vision')]
from scripts.analysis import phase4_reference_scales as study
model = study.model


class AlignedScale(unittest.TestCase):
    def test_physical_ray_round_trip(self):
        origin = np.array([179,191])
        for scale in model.SCALES:
            corner,sampled,aligned = model.coordinates(origin,scale)
            pixel = np.arange(128)[:,None]
            np.testing.assert_allclose(255.5+(corner+aligned-255.5)/scale,origin+pixel)
            np.testing.assert_allclose(255.5+scale*(sampled-255.5),corner+pixel)
            if scale==1.:
                np.testing.assert_array_equal(sampled,origin+pixel)
                np.testing.assert_array_equal(aligned,sampled-origin)
        for pos,value in [([10,20],1.7),([0,10],.875),([100.,100.],1.),([100],1.)]:
            with self.assertRaises(ValueError):
                model.coordinates(pos,value)

    def test_uncertainty_counts_all_scales(self):
        station = dict(valid=True,visible=[True,True],cycle=[.2,.2],mask=True,plane=[True,True])
        item = dict(origin=[180,190],uncut=True,stations=[station]*6)
        points = np.zeros((6,12,2))
        points[:,0,0] = [0.,1.,2.,3.,4.,100.]
        row = dict(digest='1'*64,predictions=[deepcopy(item) for _ in range(6)],points=points)
        stats = study.describe(row)
        self.assertAlmostEqual(stats['cell_rms_px'][0],np.sqrt(2.))
        self.assertEqual(stats['support'],5)
        row['predictions'][0]['origin'] = [181,190]
        with self.assertRaisesRegex(ValueError,'different rays'):
            study.describe(row)

    def test_registered_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(study.sha(root/'summary.json'),'e09bc7234e89309ec7cfa2f462f42bf1bd90adcfb90ef2fb538b524007f66ce9')
        self.assertEqual(study.read(root/'start.json'),study.plan())
        self.assertEqual(study.read(root/'lock.json')['start'],study.sha(root/'start.json'))
        rows = study.read(root/'scores.json')
        s = study.read(root/'summary.json')
        self.assertEqual(s,dict(study.summarize(rows),lock=study.sha(root/'lock.json'),scores=study.sha(root/'scores.json')))
        self.assertEqual([g['intact']['large'] for g in s['groups'].values()],[92,4,4,0])
        self.assertFalse(s['eligible'] or s['qualification'] or s['authority'])
        rows.popitem()
        with self.assertRaisesRegex(ValueError,'incomplete panel'):
            study.summarize(rows)
