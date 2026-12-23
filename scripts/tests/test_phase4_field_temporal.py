"""Verify two fresh stationary observations, their optical lock and the material audits."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_temporal as study
from phase4_field_temporal import HOME,ROOT,trial,task,sha,read

WORK = HOME/study.ID
FIELD = HOME/trial.ID/'field'
PIN = 'd5a99799ab30679058741633c9e79961101101e4ffc522acedf60806fa216455'


class TemporalReview(unittest.TestCase):
    def test_frozen_evidence(self):
        self.assertEqual(sha(WORK/'summary.json'),PIN)
        cfg = read(WORK/'start.json')
        self.assertEqual(cfg['source'],sha(FIELD/'lock.json'))
        self.assertEqual(cfg['physical'],sha(FIELD.parent/'lock.json'))
        self.assertEqual(cfg['spec'],sha(trial.SPEC))
        self.assertEqual(cfg['design'],read(trial.SPEC)['temporal'])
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
            self.assertEqual('field_3' in rec['shots'],'extra' in base[n]['field'])
            if 'field_3' in rec['shots']:
                self.assertEqual(base[n]['field']['extra']['digest'],data['rows'][n]['wide']['field_3']['digest'])
        for m in report['results'].values():
            self.assertEqual(m['shots']+m['missing'],8)
            self.assertEqual(m['pairs'],read(FIELD/'summary.json')['extra'])
            self.assertEqual(m['verified']+m['false_plan'],m['proposals'])
            if m['screen']:
                self.assertTrue(all(m['post'][k] for k in study.SLOTS[:2]))
                self.assertEqual(m['false_plan']+m['false_clear'],0)

    def test_changed_material_or_credit(self):
        data = read(WORK/'scores.json')
        rows,reviews = data['rows'],data['reviews']
        n = next(k for k in rows if reviews[k]['prefix'])
        changed = deepcopy(reviews)
        changed[n]['prefix']['before']['nodes'] = 'different'
        result = study.summarize(rows,changed)
        self.assertFalse(result['matched'][n])
        self.assertFalse(result['results']['native']['screen'])
        for key in ('framing','common','solo'):
            bad = deepcopy(reviews)
            rec = bad[n]['shots']['field_2']['native'][key]
            flag = 'confirmed' if key=='framing' else 'verified'
            rec[flag] = not rec[flag]
            with self.assertRaises(ValueError):
                study.summarize(rows,bad)

    def test_mixed_or_stale_pair(self):
        data = read(WORK/'scores.json')
        group = next(v['views']['native'] for v in data['rows'].values() if len(v['wide'])==2)
        shots = group['items']
        rows = {k:x['row'] for k,x in shots.items()}
        a,b = rows.values()
        anchor = dict(work=dict(q=a['q'],jaws=a['jaws'],digest='1'*64,post_digest='2'*64),
                      sensor=a['shutter']['sensor'],accepted=True,
                      verdict=dict(status='BELOW_CERT',closures=2,prefix=5))
        for bad in (dict(b,steps=a['steps']),dict(b,digest=a['digest']),dict(b,wide=a['wide']),
                    dict(b,q=[0.]*6),dict(b,jaws=[1.,0.]),dict(b,stamp=a['stamp']),
                    dict(b,cam_t=[10.]*3),dict(b,shutter=dict(b['shutter'],surface=-1)),
                    dict(b,shutter=dict(b['shutter'],epoch=-1))):
            with self.assertRaisesRegex(ValueError,'stale image pair'):
                task.propose(shots,dict(rows,field_3=bad),anchor,None,None)
        with self.assertRaisesRegex(ValueError,'missing independent exposure'):
            task.propose(shots,dict(field_2=a),anchor,None,None)
