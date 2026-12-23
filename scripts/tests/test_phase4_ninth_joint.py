"""Check shift direction, weak or ambiguous responses and the frozen paired diagnostic."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_ninth_joint_audit as study
from phase4_ninth_joint_audit import HOME,ROOT,prior,read,sha,joint

P = HOME/study.ID
PIN = 'acd043b85bf687926cc9ae2a47d08c24252d2716382d594d5ec90d9be607f42f'


class JointRayTests(unittest.TestCase):
    def test_current_only_is_not_a_valid_reference_pair(self):
        archive = read(HOME/prior.ID/'scores.json')
        joint_data = read(P/'scores.json')
        unique = {}
        for r,v,w in zip(archive['rows'],archive['truth'],joint_data['labels'],strict=True):
            h = r['images'][1]
            def accurate(q,score):
                return sum(e is not None and e<=4. and p[2]>0. for e,p in
                           zip(score['error_px'][1],q['xyz'],strict=True))>=3
            a = accurate(archive['frames'][h]['9'],v['9'])
            b = accurate(joint_data['frames'][h],w)
            self.assertEqual(unique.setdefault(h,(a,b)),(a,b))
        self.assertEqual(len(unique),186)
        self.assertEqual(sum(a for a,b in unique.values()),55)
        self.assertEqual(sum(b for a,b in unique.values()),133)
        self.assertEqual(sum(a and not b for a,b in unique.values()),22)
        s = read(P/'summary.json')
        self.assertEqual((s['accepted'],s['results']['all']['matched']),(0,0))
        self.assertFalse(s['screen'])

    def test_joint_margin_and_direction(self):
        a = np.zeros((60,80))
        b = a.copy()
        a[21,12],a[15,35],b[25,32] = .91,.90,.98
        self.assertIsNone(joint.model.peak(a))
        self.assertEqual(joint.pair(a,b,[20.,4.]),[42.,51.])
        self.assertIsNone(joint.pair(a,b,[-20.,-4.]))
        self.assertIsNone(joint.pair(a,b,None))
        a[21,12] = .77
        self.assertIsNone(joint.pair(a,b,[20.,4.]))
        a[21,12],b[19,55] = .92,.97
        self.assertIsNone(joint.pair(a,b,[20.,4.]))

    def test_observed_anchors_only(self):
        p = np.zeros((4,4,3))
        p[:,0,2],p[:,2,2],p[:,2,0] = .13,.13,-.013
        k = np.array([910.,910.,175.,159.])
        np.testing.assert_allclose(joint.spacing(p,k),[35.,0.],rtol=0.,atol=1.e-12)
        p[1:3,0] = 0.
        self.assertIsNone(joint.spacing(p,k))
        p[1,2] = np.nan
        with self.assertRaises(ValueError):
            joint.spacing(p,k)

    def test_all_observations_and_negatives(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['source'],sha(HOME/prior.ID/'summary.json'))
        data = read(P/'scores.json')
        labels = data.pop('labels')
        h = sha256((json.dumps(data,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        frames = data['frames']
        ref = read(HOME/prior.ID/'scores.json')
        s = study.summarize(frames,labels,ref)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertEqual(s['results']['all']['pairs'],262)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        changed = deepcopy(frames)
        changed.pop(next(iter(frames)))
        with self.assertRaises(ValueError):
            study.summarize(changed,labels,ref)
        bad = deepcopy(frames)
        bad[next(iter(frames))]['reversed_hits'][0] = True
        self.assertFalse(study.summarize(bad,labels,ref)['screen'])
