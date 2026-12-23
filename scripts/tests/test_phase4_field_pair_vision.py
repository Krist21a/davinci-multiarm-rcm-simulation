"""Cross-check native sensor coverage, original crop support and independent optical receipts."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_pair_vision as study
from phase4_field_pair_vision import ROOT,HOME,read,sha,optics

BASE = HOME/study.trial.ID
P = HOME/study.ID
PIN = 'f10d5bed38c8b1460627f814a42f6de0f01978375f1147b791b53064442b5fa3'


class ParkedLandmarks(unittest.TestCase):
    def test_prediction_and_score_separation(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(cfg['spec'],sha(study.trial.SPEC))
        self.assertEqual(cfg['source'],sha(BASE/'field/lock.json'))
        self.assertEqual(cfg['physical'],sha(BASE/'lock.json'))
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h,k)
        data = read(P/'scores.json')
        checks = data.pop('reviews')
        h = sha256((json.dumps(data,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        rows = data['rows']
        report = study.summarize(rows,checks)
        self.assertEqual(dict(report,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
                              parent=sha(BASE/'field/summary.json')),read(P/'summary.json'))
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials'])
        original = read(BASE/'field/scores.json')
        for n,r in checks.items():
            self.assertEqual(r['verified'],original[n]['verified'])
            self.assertEqual(r['scenario'],original[n]['field']['scenario'])
            self.assertEqual(len(rows[n]),len(original[n]['field']['shots']))
            for key,pair in rows[n].items():
                self.assertEqual(list(pair),list(study.METHODS))
                if r['verified']:
                    self.assertEqual(len({v['wide'] for v in pair.values()}),1)
                    self.assertEqual(len({v['digest'] for v in pair.values()}),3)
                    self.assertIsNone(r['shots'][key]['center']['capture_ms'])
        for r in report['results'].values():
            self.assertEqual(r['samples']+r['missing'],12)
            self.assertEqual(r['positive'],r['confirmed']+r['false_clear'])
            self.assertEqual(r['screen'],all(r['post'][n] for n in study.SLOTS[:2]) and r['false_clear']==0)

    def test_unsupported_confirmation_is_rejected(self):
        scores = read(P/'scores.json')
        n,key = next((n,k) for n,seq in scores['rows'].items() for k,q in seq.items()
                     if q['native'] and q['native']['result']['clear'])
        bad = deepcopy(scores)
        bad['reviews'][n]['shots'][key]['native']['error_mm']['pivot'] = 3.
        with self.assertRaises(ValueError):
            study.summarize(**bad)
        bad = deepcopy(scores)
        bad['rows'][n][key]['native']['result']['supports'][3]['metal'] = 0
        with self.assertRaises(ValueError):
            study.summarize(**bad)
        bad = deepcopy(scores)
        bad['rows'][n][key]['native']['result']['authority'] = True
        with self.assertRaises(ValueError):
            study.summarize(**bad)

    def test_actual_crop_and_depth_support(self):
        c = optics.CENTER
        bank = np.array([c-5.,c+5.])
        shape = optics.work.SHAPE
        point = c+np.array([0.,(shape[0]-1.)/(2.*optics.RATIO)-1.])
        near = optics.margins(shape,[point],bank,[])
        full = optics.margins(optics.work.FULL,[point],bank,[])
        self.assertAlmostEqual(near['edge_px'],1.)
        self.assertFalse(optics.clear(near,18.))
        self.assertTrue(optics.clear(full,18.))
        for shift in (0.,28.):
            box = np.array([c+[5.+shift,0.],c+[45.+shift,50.]])
            self.assertFalse(optics.clear(optics.margins(shape,[c],bank,[box]),18.))
        rgb = np.full((9,9,3),[70,80,92],np.uint8)
        depth = np.full((9,9),.115,np.float32)
        valid = np.ones((9,9),bool)
        pivot = np.array([0.,0.,.115])
        def support():
            return optics.support((rgb,depth,valid),optics.C-4.,pivot)['metal']
        self.assertEqual(support(),49)
        depth[:] = .035
        self.assertEqual(support(),0)
        depth[:] = .115
        valid[:] = False
        self.assertEqual(support(),0)
        valid[:] = True
        rgb[:] = 115
        self.assertEqual(support(),0)
