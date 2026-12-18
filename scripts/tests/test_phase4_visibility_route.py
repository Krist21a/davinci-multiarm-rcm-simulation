"""A missing optical feature can change scale before the first geometric check only."""
from copy import deepcopy
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('learn','analysis','task','tests','vision')]
import phase4_visibility_route as study

# The project test runtime has no CUDA reader. Load only the optical routing function.
spec = spec_from_file_location('visibility_worker_unit',study.WORKER)
worker = module_from_spec(spec)
with patch.dict(sys.modules,phase4_bank_route_worker=SimpleNamespace(Calibrated=object,transport=None)):
    spec.loader.exec_module(worker)
choose = worker.choose


class VisibilityRoute(unittest.TestCase):
    def test_native_aperture_and_bank_veto(self):
        labels = np.zeros((128,128),np.uint8)
        visible = np.ones(15,bool)
        paired = np.ones(6,bool)
        def routed():
            return study.verify(choose(visible,labels,paired))
        self.assertFalse(routed())
        visible[11] = False
        self.assertFalse(routed())
        visible[3] = False
        self.assertTrue(routed())
        paired[0] = False
        self.assertFalse(routed())
        paired[0] = True
        labels[10,10:12] = 1
        self.assertFalse(routed())
        with self.assertRaises(ValueError):
            choose(visible,labels[:64],paired)
        with self.assertRaisesRegex(ValueError,'invalid scale'):
            study.verify(dict(choose(visible,labels,paired),scale=1.125))

    def test_all_original_histories_preserved(self):
        root = study.HOME/study.ID
        self.assertEqual(study.sha(root/'summary.json'),'0300959628e87aa2b10157424aec3c35edc273b376ef95b2d6e7ae6b765974e5')
        self.assertEqual(study.read(root/'start.json'),study.plan())
        self.assertEqual(study.read(root/'lock.json')['start'],study.sha(root/'start.json'))
        rows = study.read(root/'scores.json')
        s = study.read(root/'summary.json')
        self.assertEqual(s,dict(study.summarize(rows),lock=study.sha(root/'lock.json'),scores=study.sha(root/'scores.json')))
        self.assertEqual(s['entry'],dict(n=124,native=119,intact=122,lost=0,zoom=3))
        self.assertEqual((s['post']['n'],s['post']['intact'],s['same_history']),(244,0,20))
        self.assertEqual(sum(v['intact'] for v in s['sensitivity'].values()),126)
        self.assertTrue(s['eligible'])
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trajectories'])
        for k in ('wide','narrow'):
            bad = deepcopy(rows)
            bad['history'][study.SLOTS[0]]['second'][k] = False
            self.assertFalse(study.summarize(bad)['eligible'])
        name = next(k for k in rows['frames'] if not k.endswith('/pair'))
        rows['frames'][name]['intact'] = True
        self.assertFalse(study.summarize(rows)['eligible'])
