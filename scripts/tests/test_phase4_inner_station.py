"""Offline reproducibility of final camera disagreements and material visibility."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_inner_station as study
from phase4_inner_station import HOME,ROOT,read,sha,previous


def receipt(test,module,pin,payload,result):
    p = HOME/module.ID
    cfg = read(p/'start.json')
    test.assertEqual(sha(p/'summary.json'),pin)
    test.assertEqual(cfg.get('reference',cfg.get('witness')),module.PIN)
    for f,h in cfg['inputs'].items():
        test.assertEqual(sha(ROOT/f),h,f)
    h = sha256((json.dumps(payload,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
    test.assertEqual(read(p/'lock.json'),dict(start=sha(p/'start.json'),predictions=h))
    test.assertEqual(read(p/'summary.json'),dict(result,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
    test.assertFalse(result['authority'] or result['qualification'] or result['independent_trials'])


class InnerStationTests(unittest.TestCase):
    def test_bearing_depth_and_metric(self):
        x = read(HOME/previous.ID/'scores.json')
        raw = x['records']
        s = previous.summarize(raw,x['physical'])
        receipt(self,previous,'33dd2d0e46b8347827e304ebd7863a79441a02fd35ed2a4c731e3a4b8dc1b45d',raw,s)
        self.assertEqual((s['observations'],s['paired']),(15,3))
        summary = s['terminal']
        self.assertTrue(all(r['both_visible']==1 for r in summary.values()))
        self.assertFalse(summary['probe_1_0']['guarded'])
        self.assertIsNone(summary['probe_2_0']['parts_mm'])
        for n in ('probe_0_0','probe_3_0'):
            self.assertTrue(summary[n]['guarded'])
            self.assertGreater(summary[n]['parts_mm']['bearing'],.18)
        raw['probe_1_0'][-1]['partition']['parts_mm']['depth'] = 0.
        with self.assertRaises(ValueError):
            previous.summarize(raw,x['physical'])

    def test_missing_patch_and_substitution(self):
        rows = read(HOME/study.ID/'scores.json')['records']
        s = study.summarize(rows)
        receipt(self,study,'f3640706755c20f9e98ef97bea7d21144d281a8c5e2e231920ef0f7c5d3dbe7c',[r['frame'] for r in rows],s)
        history,park,online = s['results'].values()
        self.assertEqual([r['covered'][0] for r in (history,park,online)],[0,0,0])
        self.assertEqual([r['methods']['nearest']['raw']['false_quiet'] for r in (history,park,online)],[49,6,1])
        self.assertEqual((park['choices'],online['choices']),({'4':24},{'4':15}))
        self.assertEqual(history['methods']['nearest']['scaled']['false_pull'],11)
        missing = deepcopy(rows[-1])
        missing['masks'] = [3]*len(missing['masks'])
        missing['common'] = list(missing['masks'])
        nearest,details = study.observations(missing)
        self.assertIsNone(nearest)
        self.assertEqual(details['nearest']['raw'],study.old.UNKNOWN)
        missing['masks'][0] = 7
        with self.assertRaises(ValueError):
            study.observations(missing)

    def test_first_visible_is_not_selected_by_grade(self):
        x = dict(common=[15]*9,masks=[3,7]+[15]*7,delta=[[1.]*4 for _ in range(9)])
        x['delta'][1] = [-1.,0.,1.,1.]
        nearest,values = study.observations(x)
        self.assertEqual(nearest,'2')
        self.assertEqual(values['nearest']['raw'],study.old.UNKNOWN)
        self.assertEqual(values['3']['raw'],'would_pull')
