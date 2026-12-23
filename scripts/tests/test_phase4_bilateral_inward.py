"""Recompute one-sided optical votes, image separation and error counts from receipts."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_bilateral_inward_audit as study
from phase4_bilateral_inward_audit import HOME,ROOT,eye,read,sha

P = HOME/study.ID
PIN = '9f717f389a01932dff05eea5c53c4f9e63c969a249c3eff953db4ab905cdd77a'


class InwardTests(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(cfg['pins'],study.PINS)
        for group,h in cfg['pins'].items():
            self.assertEqual(sha(HOME/group/'summary.json'),h)
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        data = read(P/'scores.json')
        rows = data['records']
        prior = {n:r['observation'] for n,r in read(HOME/study.V3/'audit/scores.json').items()}
        self.assertEqual(data['witness'],sha(HOME/study.V3/'audit/lock.json'))
        raw = [{k:v for k,v in r.items() if k not in ('labels','state')} for r in rows]
        for r in raw:
            if r['group']==study.V3:
                a = prior[r['slot']]
                i = study.live.task.TICKS.index(r['tick'])
                self.assertEqual(r['images'],a['images'][:3]+a['images'][3+i*2:5+i*2])
                self.assertEqual(r['cohort'],'v3_prefix' if i<3 else 'v3_changed')
            self.assertFalse(r['prediction']['authority'])
        obj = dict(witness=data['witness'],records=raw)
        h = sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))

    def test_summary_and_counterexamples(self):
        rows = read(P/'scores.json')['records']
        s = read(P/'summary.json')
        report = study.summarize(rows,s['prefixes'])
        self.assertEqual(dict(report,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
            verification=sha(HOME/study.V3/'audit/summary.json')),s)
        self.assertEqual(s['matched'],4)
        self.assertEqual(s['results']['history']['paired'],189)
        self.assertEqual(s['results']['v3_prefix']['new'],0)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for r in rows:
            votes = list(r['prediction']['votes'].values())
            self.assertEqual(votes,sorted(votes,reverse=True))
        bad = deepcopy(rows)
        bad[0]['prediction']['votes']['reserve'] = not bad[0]['prediction']['votes']['reserve']
        with self.assertRaises(ValueError):
            study.summarize(bad,s['prefixes'])

    def test_missing_and_corrupt_measurements(self):
        rows = read(P/'scores.json')['records']
        r = next(x for x in rows if x['prediction']['votes']['reserve'])
        self.assertFalse(any(eye.inward(r['native'],None)['votes'].values()))
        self.assertFalse(eye.inward(None,r['channels'])['votes']['texture'])
        x = deepcopy(r['native'])
        x['patches']['teeth']['mm'] += .30
        with self.assertRaises(ValueError):
            eye.inward(x,r['channels'])
        m = deepcopy(r['channels'])
        m['wide_outline'].update(mm=None,sides=[None,None])
        self.assertFalse(eye.inward(r['native'],m)['votes']['reserve'])
