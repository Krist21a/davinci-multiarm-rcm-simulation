"""Verify paired open observations, measured support and the optical lock."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_bite_replay as study
from phase4_field_bite_replay import HOME,ROOT,trial,task,sha,read

WORK = HOME/study.ID
FIELD = HOME/trial.ID/'field'
PIN = 'ce8a93b4d8bd04b0edc90b7c9d34e8a9fdea13f39e523acd2cf46b103bde8b8b'


class BiteReplay(unittest.TestCase):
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
        physical = read(FIELD/'scores.json')
        report = study.summarize(data['rows'],reviews,physical)
        self.assertEqual(read(WORK/'summary.json'),dict(report,lock=sha(WORK/'lock.json'),
            scores=sha(WORK/'scores.json'),parent=sha(FIELD/'summary.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials']
                         or report['active_recovery'] or report['complete_cuts'])
        self.assertEqual(report['counts']['limiter'],read(FIELD/'summary.json')['attempts'])
        self.assertEqual(report['counts']['off_axis'],read(FIELD/'summary.json')['off_axis'])
        self.assertLessEqual(report['counts']['confirmed'],read(FIELD/'summary.json')['verified'])

    def test_corrupt_reading_cannot_confirm_a_cut(self):
        data = read(WORK/'scores.json')
        physical = read(FIELD/'scores.json')
        rows = data['rows']
        for n,row in rows.items():
            if not row['frames']:
                continue
            key = next(iter(row['frames']))
            for fault in ('digest','serial','time','support','reason','step'):
                altered = deepcopy(rows)
                f = altered[n]['frames'][key]
                if fault=='digest':
                    f['image']['result']['digest'] = f['work']
                if fault=='serial':
                    f['serial'] -= 1
                if fault=='time':
                    f['image']['timely_200_ms'] = not f['image']['timely_200_ms']
                if fault=='support':
                    f['support']['accepted'] = not f['support']['accepted']
                if fault=='reason':
                    f['reason'] = 'changed'
                if fault=='step':
                    f['step'] -= 1
                with self.assertRaises(ValueError):
                    study.summarize(altered,data['reviews'],physical)

    def test_no_alarm_can_be_reclassified_as_missing(self):
        def measurement(action):
            return dict(measurement=dict(action=action))
        missing = measurement('missing')
        event = dict(timing=dict(functional=False),initial_reply=dict(current=missing),
                     adjacent=dict(reply=dict(current=missing),anchored=missing),
                     supplement=dict(accepted=False,cross=dict(action='missing'),independent=dict(action='in_band'),
                                     spans=dict(initial=missing,previous=missing)))
        self.assertTrue(study.compare.eligible(event))
        for value in ('dispersion','overstretch_veto','would_pull'):
            for field in ('initial','previous','anchored','cross','direct','supplement'):
                e = deepcopy(event)
                m = measurement(value)
                if field=='initial':
                    e['initial_reply']['current'] = m
                elif field=='previous':
                    e['adjacent']['reply']['current'] = m
                elif field=='anchored':
                    e['adjacent']['anchored'] = m
                elif field=='direct':
                    e['supplement']['independent'] = m['measurement']
                elif field=='cross':
                    e['supplement']['cross'] = m['measurement']
                else:
                    e['supplement']['spans']['initial'] = m
                self.assertFalse(study.compare.eligible(e))
        event['timing']['functional'] = True
        self.assertFalse(study.compare.eligible(event))

    def test_shadow_opinion_has_no_authority(self):
        data = read(WORK/'scores.json')
        physical = read(FIELD/'scores.json')
        for n,row in data['rows'].items():
            if not row['frames']:
                continue
            first = study.NAMES[0]
            for key in ('authority','possible','pair'):
                altered = deepcopy(data['rows'])
                alternative = altered[n]['frames'][first]['comparison']
                alternative[key] = not alternative[key]
                with self.assertRaises(ValueError):
                    study.summarize(altered,data['reviews'],physical)
