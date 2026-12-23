"""Verify two fresh stationary observations, their optical lock and the material audits."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_arrival as study
from phase4_field_arrival import HOME,ROOT,trial,task,sha,read

WORK = HOME/study.ID
FIELD = HOME/trial.ID/'field'
PIN = '73032b6241b0c6d9c36d298f8098d7303c11c7e826dbf9d832ea98bb165c16aa'


class ArrivalReview(unittest.TestCase):
    def test_frozen_evidence(self):
        self.assertEqual(sha(WORK/'summary.json'),PIN)
        cfg = read(WORK/'start.json')
        self.assertEqual(cfg['source'],sha(FIELD/'lock.json'))
        self.assertEqual(cfg['physical'],sha(FIELD.parent/'lock.json'))
        self.assertEqual(cfg['spec'],sha(trial.SPEC))
        self.assertEqual(cfg['design'],read(trial.SPEC)['assessment'])
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h,k)
        data = read(WORK/'scores.json')
        reviews = data.pop('reviews')
        h = sha256((json.dumps(data,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(WORK/'lock.json'),dict(start=sha(WORK/'start.json'),predictions=h))
        report = study.summarize(data['rows'],reviews)
        self.assertEqual(read(WORK/'summary.json'),dict(report,lock=sha(WORK/'lock.json'),
            scores=sha(WORK/'scores.json'),parent=sha(FIELD/'summary.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials']
                         or report['active_recovery'] or report['complete_cuts'])
        base = read(FIELD/'scores.json')
        for n,rec in reviews.items():
            self.assertEqual(rec['verified'],base[n]['verified'])
            self.assertEqual(rec['scenario'],base[n]['field']['scenario'])
            self.assertEqual(rec['motion'],base[n]['field'].get('approach'))
            row = data['rows'][n]
            issued = report['results'][n]['issued']
            self.assertEqual(bool(row['close']),issued)
            if issued:
                near = row['close']
                for k in study.TAGS:
                    m = near['comparison'][k]
                    if m['reason'] is None:
                        self.assertEqual(m['consistent_target'],max(m['target_mm'])<=.4)
                        self.assertEqual(m['consistent_uncut'],max(m['uncut_deg'])<=2.)
                        self.assertEqual(m['consistent_remote'],max(map(max,m['remote_deg']))<=2.)
                    self.assertEqual(near['rows'][k]['steps'],371+study.TAGS.index(k))
            if report['results'][n]['combined']:
                self.assertTrue(all(report['results'][n].values()))
        self.assertEqual(report['totals']['near_frames'],2*report['counts']['issued'])
        self.assertEqual(report['counts']['issued'],read(FIELD/'summary.json')['transfers'])
        for variant in report['variants'].values():
            self.assertEqual(variant['proposed'],variant['verified']+variant['wrong'])

    def test_timestamp_digest_and_clearance(self):
        data = read(WORK/'scores.json')
        rows,reviews = data['rows'],data['reviews']
        n = next(k for k in rows if rows[k]['close'])
        copy = deepcopy(reviews)
        copy[n]['prefix']['before']['nodes'] = 'changed'
        status = study.summarize(rows,copy)['results'][n]
        self.assertFalse(status['matched'] or status['remote'] or status['arrived'] or status['combined'])
        for field in ('steps','digest'):
            broken = deepcopy(rows)
            a,b = broken[n]['close']['rows'].values()
            b[field] = a[field]
            with self.assertRaises(ValueError):
                study.summarize(broken,reviews)
        for field in ('min_gap_mm','supported','near'):
            broken = deepcopy(reviews)
            motion = broken[n]['motion']
            motion[field] = 'wrong'
            with self.assertRaises(ValueError):
                study.summarize(rows,broken)
        disturbed = deepcopy(reviews)
        disturbed[n]['arrival']['approach_a']['gap_mm'] = .1
        result = study.summarize(rows,disturbed)['results'][n]
        self.assertFalse(result['combined'] or result['arrived'])

    def test_no_motion_on_rejection(self):
        sample = dict(complete=True,authority=False,items=dict(field_2={}),rows=dict(field_2={}),
                      decision=dict(plan=None,reason='missing features'))
        select = study.transfer.select
        self.assertIsNone(select(sample,None,None,None,None,None)['selected'])
        for invalid in (dict(sample,complete=False),dict(sample,authority=True),dict(sample,rows={}),
                        dict(sample,decision=dict(plan=None,reason=None))):
            with self.assertRaises(ValueError):
                select(invalid,None,None,None,None,None)
