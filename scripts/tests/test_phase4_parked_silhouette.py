"""Verify the optical template study including all refusals and missing views."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_parked_silhouette_audit as study
from phase4_parked_silhouette_audit import HOME,ROOT,read,sha

P = HOME/study.ID
PIN = 'a6aad7041b09c156795f2080c66058e52fedde5067a03a5637ab0fd707dbadaf'


class ParkedSilhouetteTests(unittest.TestCase):
    def test_complete_schedule(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['source'],sha(HOME/study.BASE/'field/summary.json'))
        x = read(P/'scores.json')
        checks = x.pop('checks')
        h = sha256((json.dumps(x,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        s = study.summarize(x['rows'],checks)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual(s['missing'],['probe_3_0'])
        self.assertEqual(s['exposures'],9)
        for r in s['methods'].values():
            self.assertEqual((r['clear'],r['object_frames'],r['with_object']),(5,4,0))
        for n in ('probe_0_0','probe_1_0'):
            self.assertEqual([a['separated'] for a in checks[n]],[True,False,True])
            self.assertTrue(all(a['covered'] for a in checks[n]))
            bad = deepcopy(x['rows'])
            bad[n][2]['silhouette_clear'] = True
            with self.assertRaises(ValueError):
                study.summarize(bad,checks)

    def test_rectangle_corner_and_occlusion(self):
        box = [[2,2],[4,5]]
        self.assertEqual(study.optical.rectangle(box,[[4,5],[7,8]]),0.)
        self.assertEqual(study.optical.rectangle(box,[[7,9],[8,10]]),5.)
        self.assertEqual(study.optical.gap(study.np.asarray([[3,3]]),box),0.)
