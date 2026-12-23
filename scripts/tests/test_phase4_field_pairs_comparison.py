"""Bind both paired optical estimates to new physical arrivals and their original comparator."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_pairs_comparison as study
from phase4_field_pairs_comparison import ROOT,HOME,read,sha,view,path

FIELD = HOME/study.trial.ID/'field'
OLD = study.OLD/'field'
WORK = HOME/study.ID
SINGLE = HOME/study.FOLLOW
PIN = '537ed097a6cec1ee4b1056a601a470189d8ecaa6582037acfbc46c695ba253ab'
COMPARISON = '5bc10a1309948449d606fcdad4d3e3c632ba290dfe4642dcb1b153119b6ed522'


class PairedReplay(unittest.TestCase):
    def test_both_analyses(self):
        self.assertEqual(sha(WORK/'summary.json'),PIN)
        parent = FIELD
        data = read(WORK/'scores.json')
        for f in (WORK,SINGLE):
            cfg = read(f/'start.json')
            self.assertEqual(cfg['source'],sha(parent/'lock.json'))
            self.assertEqual(cfg['physical'],sha(FIELD.parent/'lock.json'))
            for k,h in cfg['inputs'].items():
                self.assertEqual(sha(ROOT/k),h,k)
            report = read(f/'scores.json')
            checks = report.pop('reviews')
            h = sha256((json.dumps(report,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
            self.assertEqual(read(f/'lock.json'),dict(start=sha(f/'start.json'),predictions=h))
            if f==WORK:
                self.assertEqual(cfg['spec'],sha(study.trial.SPEC))
                s = view.summarize(report['rows'],checks)
            else:
                self.assertEqual(cfg['calibration'],path.live.eyes.work.CALIBRATION)
                s = path.summarize(report['rows'],checks,data)
                self.assertEqual(s['temporal_confirmations'],0)
            self.assertEqual(read(f/'summary.json'),dict(s,lock=sha(f/'lock.json'),
                scores=sha(f/'scores.json'),parent=sha(parent/'summary.json')))
            self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
            for m in s['results'].values():
                self.assertEqual(m['samples']+m['missing'],12)
            parent = f

    def test_frozen_start(self):
        self.assertEqual(sha(SINGLE/'comparison.json'),COMPARISON)
        data = read(SINGLE/'comparison.json')
        rows = data['rows']
        def compare(records):
            return study.summarize(records,read(OLD/'scores.json'),read(FIELD/'scores.json'),
                                   read(OLD/'summary.json'),read(FIELD/'summary.json'))
        result = compare(rows)
        self.assertEqual(data,dict(result,rows=rows,old=sha(OLD/'summary.json'),current=sha(FIELD/'summary.json'),
            view=sha(WORK/'summary.json'),restart=sha(SINGLE/'summary.json'),script=sha(Path(study.__file__))))
        self.assertFalse(result['authority'] or result['qualification'] or result['independent_trials']
                         or result['active_recovery'] or result['complete_cuts'])
        bad = deepcopy(rows)
        for item in bad.values():
            item['after']['nodes'] = 'x'*64
        self.assertEqual(compare(bad)['matched'],0)
        self.assertFalse(compare(bad)['paired_screen'])
        bad = deepcopy(rows)
        for item in bad.values():
            item['after']['images'].pop('advanced',None)
        self.assertFalse(compare(bad)['paired_screen'])
        bad = deepcopy(rows)
        next(iter(bad.values()))['after']['seed'] += 1
        with self.assertRaises(ValueError):
            compare(bad)
