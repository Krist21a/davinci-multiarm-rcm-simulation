"""Check the metal boundary independently of the sealed first-bite screen."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entry_occlusion_replay as study
from phase4_entry_occlusion_replay import ROOT,HOME,read,sha,optic

P = HOME/study.ID
PIN = 'a9d2a86bc16e1313c04f0349341989bef8a5e62fdd3000faca3003604dd97574'


class MixedRim(unittest.TestCase):
    def test_evidence(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        self.assertEqual(study.plan(study.PIN),read(P/'start.json'))
        scores = read(P/'scores.json')
        reviews = scores.pop('reviews')
        h = sha256((json.dumps(scores,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        start = read(P/'start.json')
        summary = study.summarize(scores['rows'],reviews,start)
        self.assertEqual(dict(summary,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),
                         read(P/'summary.json'))
        self.assertEqual((summary['batches'],summary['records'],len(reviews)),(119,445,234))
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['independent_trials'])
        totals = summary['results']
        for k,v in totals['all'].items():
            self.assertEqual(v,totals['examined'][k]+totals['remaining'][k])
        for result in totals.values():
            for key in study.METHODS:
                self.assertEqual(result[key],result[key+'_verified']+result[key+'_false'])
            self.assertEqual(result['gain']-result['loss'],
                             result['candidate_verified']-result['baseline_verified'])
        h = next(h for h,v in start['groups'].items() if 'phase4_field_pairs_v1/probe_1_0' in v)
        m = scores['rows'][h]['result']
        self.assertEqual(m['baseline']['failed_at'],'wall')
        self.assertFalse(reviews[h]['consumed'])
        changed = deepcopy(scores['rows'][h])
        changed['result']['evidence'][0]['gap_mm'] = 0.
        with self.assertRaises(ValueError):
            study.summarize({**scores['rows'],h:changed},reviews,start)

    def test_partial_foreground(self):
        blade = np.arange(12)<8
        wall = ~blade
        valid = np.ones(12,bool)
        depth = np.where(blade,.124,.129)
        detect = optic.mixed
        self.assertAlmostEqual(detect(True,depth,valid,blade,wall)['gap_mm'],5.)
        self.assertIsNone(detect(False,depth,valid,blade,wall))
        self.assertIsNone(detect(True,depth,valid,wall,blade))
        self.assertIsNone(detect(True,depth,valid,blade,valid))
        self.assertIsNone(detect(True,np.where(blade,.128,.129),valid,blade,wall))
        self.assertIsNone(detect(True,depth[:10],valid[:10],blade[:10],wall[:10]))
        valid[0] = False
        self.assertIsNone(detect(True,depth,valid,blade,wall))

    def test_no_credit_for_failed_geometry(self):
        p = dict(exact=True,lost=6,off_axis=0,forward=True,room_mm=.1,travel_mm=2.9,encoder_mm=.001)
        r = dict(accepted=True,tip_mm=.04,front_mm=.38,change_mm=.01)
        self.assertTrue(study.verified(p,r))
        for k,v in [('off_axis',1),('lost',5),('room_mm',0.),('travel_mm',3.01),('forward',False)]:
            self.assertFalse(study.verified(dict(p,**{k:v}),r))
        for k,v in [('tip_mm',.05),('front_mm',.41),('accepted',False)]:
            self.assertFalse(study.verified(p,dict(r,**{k:v})))
