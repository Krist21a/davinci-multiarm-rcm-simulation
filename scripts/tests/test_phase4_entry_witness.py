"""Do not treat absent depth or an unsupported bank as an intact initial reference."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_entry_witness as study
from phase4_entry_witness import read,sha
from phase4_entry_witness_worker import trace_path


class WideReference(unittest.TestCase):
    def test_first_ray_and_both_segments(self):
        mask = np.zeros((16,16),dtype=int)
        depth = np.full(mask.shape,.1,dtype=np.float32)
        rgb = np.zeros((*mask.shape,3),dtype=np.uint8)
        uv = np.array([[3.,5.],[6.,5.],[9.,5.]])
        centres = np.column_stack([-.1*uv,np.full(3,.1)])
        loc = dict(uv=uv,centres=centres,K=np.array([1.,1.,0.,0.]),mask=mask,depth=depth,
                   off=np.array([0,0]))
        calls = []
        def first(points):
            calls.append(points[0])
            return np.rint(points[0])
        self.assertFalse(any(v['fail'] for v in trace_path(loc,rgb,depth,first)))
        self.assertEqual(len(calls),1)
        mask[5,3] = 1
        depth[5,8] = .103
        failures = [v for v in trace_path(loc,rgb,depth,first) if v['fail']]
        self.assertEqual([(v['segment'],v['fail']) for v in failures],[(0,'mask'),(1,'depth')])
        self.assertEqual(failures[0]['labels'][1][1],1)
        self.assertEqual(failures[1]['raw'][1][1],float(depth[5,8]))

    def test_require_all_attempts_and_rejections(self):
        success = dict(samples=8,accepted=True,stage='intact',reason='intact_bilateral',failed=[])
        refusal = dict(samples=0,accepted=False,stage='stations',reason='no_aperture',failed=[])
        rows = {n+'/'+s:dict(pair=deepcopy(success),second=deepcopy(refusal))
                for n in study.TRIAL_NAMES for s in study.SLOTS}
        row = next(iter(rows.values()))
        row['second'] = deepcopy(success)
        self.assertEqual(study.summarize(rows)['false_intact'],1)
        row['pair']['failed'].append('mask')
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'3d3237467f0a0b835ee8ae327e6c1aa0f8a0c2a45b91f7102df0ef5bc7b398bf')
        self.assertEqual(sha(root/'lock.json'),'b36dad29462197ef6b5052d87df55048386a491a6f87c0df06ee5d89b4bdb300')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['arrivals'],report['intact'],report['post']),(44,41,39))
        self.assertEqual(report['stages']['depth'],3)
        self.assertEqual((report['false_intact'],report['missing_post']),(0,5))
        del rows[next(iter(rows))]
        with self.assertRaises(ValueError):
            study.summarize(rows)
