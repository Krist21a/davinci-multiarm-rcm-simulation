"""Verify two fresh stationary observations, their optical lock and the material audits."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_stage_replay as study
from phase4_field_stage_replay import HOME,ROOT,trial,task,sha,read

WORK = HOME/study.ID
FIELD = HOME/trial.ID/'field'
PIN = '497648157fc99ec9d83bbfb906cbd460485cbe6f7f2ed0b960a503f30b654bef'


class StagedReview(unittest.TestCase):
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
        ref = {k:r['baseline'] for k,r in reviews.items()}
        baseline = study.arrival.summarize(data['rows'],ref)
        report = study.summarize(data['rows'],reviews,baseline)
        self.assertEqual(read(WORK/'summary.json'),dict(report,lock=sha(WORK/'lock.json'),
            scores=sha(WORK/'scores.json'),parent=sha(FIELD/'summary.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials']
                         or report['active_recovery'] or report['complete_cuts'])
        self.assertEqual(report['counts']['adjustments'],read(FIELD/'summary.json')['adjustments'])
        self.assertEqual(report['counts']['work'],read(FIELD/'summary.json')['work_count'])
        source = read(FIELD/'scores.json')
        for n,x in reviews.items():
            self.assertEqual(x['baseline']['motion'],source[n]['field'].get('approach'))
            self.assertEqual(x['baseline']['verified'],source[n]['verified'])
            self.assertEqual(x['paired']['matched'],x['paired']['states'][0]==x['paired']['states'][1])
            if report['results'][n]['confirmed']:
                self.assertTrue(all(v for k,v in report['results'][n].items() if k!='limiter'))
                self.assertEqual(len(x['endpoints']),2)
                self.assertTrue(all(study.prior.admissible(e) for e in x['paths'].values()))

    def test_changed_images_and_measurements(self):
        data = read(WORK/'scores.json')
        base = read(WORK/'summary.json')['baseline']
        rows,reviews = data['rows'],data['reviews']
        n = next(n for n,x in reviews.items() if x['endpoints'])
        for key in ('digest','time','reverse','proof','shutter','pair','omission','limiter'):
            copy = deepcopy(rows)
            damaged = deepcopy(reviews)
            episode = copy[n]['placement']
            a,b = [episode['rows'][k] for k in study.STAGE]
            if key=='digest':
                b['digest'] = a['digest']
            if key=='time':
                b['steps'] = a['steps']
            if key=='shutter':
                b['shutter']['serial'] = a['shutter']['serial']
            if key=='omission':
                damaged[n]['endpoints'].pop(study.STAGE[0])
            if key=='reverse':
                source = next(x['placement'] for x in copy.values() if x['placement'] and x['placement']['reverse'])
                source['reverse']['adjacent'].reverse()
            if key=='proof':
                record = next(x['placement'] for x in copy.values() if x['placement'] and
                              x['placement']['staged'] and x['placement']['staged']['proof'])
                record['staged']['proof']['ids'][0] = 'changed'
            if key=='limiter':
                target = next(r for r in copy.values() if r['reservation'])
                target['reservation'] = None
            if key=='pair':
                damaged[n]['paired']['states'][0]['nodes'] = 'different'
            with self.assertRaises(ValueError):
                study.summarize(copy,damaged,base)

    def test_unconfirmed_new_pose(self):
        data = read(WORK/'scores.json')
        base = read(WORK/'summary.json')['baseline']
        rows,reviews = data['rows'],data['reviews']
        n = next(n for n,v in reviews.items() if v['endpoints'])
        for k in study.STAGE:
            for tag in ('paths','endpoints','support'):
                changed = deepcopy(reviews)
                r = changed[n]
                if tag=='paths':
                    r['paths'][k]['room_mm'] = .30
                if tag=='endpoints':
                    r['endpoints'][k]['geometry'] = False
                if tag=='support':
                    r['endpoints'][k]['support'] = None
                result = study.summarize(rows,changed,base)['results'][n]
                self.assertFalse(result['confirmed'])

    def test_full_frame_shutter_sequence(self):
        rec = read(WORK/'scores.json')['rows']
        for row in rec.values():
            block = row['placement']
            if not block:
                continue
            selected = block['decision']
            self.assertFalse(selected['issued'])
            if selected['reason'] is None:
                self.assertTrue(selected['supported'])
                self.assertLessEqual(selected['candidate']['travel_mm'],.4)
                self.assertEqual([v['steps'] for v in block['rows'].values()],[371,372,387,388])
                self.assertEqual([v['shutter']['serial'] for v in block['rows'].values()],[4,5,6,7])
