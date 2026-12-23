"""No temporal credit for simultaneous views. Trace proposals to unmodified camera packets."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_restart as study
from phase4_field_restart import ROOT,HOME,read,sha

P = HOME/study.ID
BASE = HOME/study.parent.ID
PIN = '97f12b6ae5b077428b7991e2fc3a73aa6c1459e4eb2dcefdf45688d98084e810'


class ParkedApproach(unittest.TestCase):
    def test_evidence(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(cfg['source'],sha(BASE/'lock.json'))
        self.assertEqual(cfg['physical'],sha(HOME/study.trial.ID/'lock.json'))
        self.assertEqual(cfg['calibration'],study.live.eyes.work.CALIBRATION)
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h,k)
        scores = read(P/'scores.json')
        reviews = scores.pop('reviews')
        h = sha256((json.dumps(scores,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        source = read(BASE/'scores.json')
        summary = study.summarize(scores['rows'],reviews,source)
        self.assertEqual(dict(summary,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
                              parent=sha(BASE/'summary.json')),read(P/'summary.json'))
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['independent_trials']
                         or summary['temporal_confirmations'])
        for kind,r in summary['results'].items():
            self.assertEqual(r['samples']+r['missing'],12)
            self.assertEqual(r['verified']+r['failed_geometry'],r['proposals'])
            self.assertLessEqual(r['joint'],r['verified'])
            self.assertLessEqual(r['joint'],read(BASE/'summary.json')['results'][kind]['confirmed'])
            for n,seq in scores['rows'].items():
                last = seq.get(study.KEYS[-1])
                expected = bool(last and last[kind] and source['reviews'][n]['verified'] and
                    source['reviews'][n]['shots'][study.KEYS[-1]][kind]['confirmed'] and
                    reviews[n][study.KEYS[-1]][kind]['verified'])
                self.assertEqual(expected,r['post'][n])

    def test_unverified_approaches(self):
        scores = read(P/'scores.json')
        source = read(BASE/'scores.json')
        n,key,kind = next((n,key,kind) for n,seq in scores['reviews'].items() for key,g in seq.items()
                          for kind,r in g.items() if r and r['verified'])
        for column,value in [('gap_mm',.39),('aligned',False),('geometry',False)]:
            changed = deepcopy(scores)
            changed['reviews'][n][key][kind][column] = value
            with self.assertRaises(ValueError):
                study.summarize(**changed,source=source)
        for field,value in [('tip_mm',.41),('slit_mm',.16)]:
            changed = deepcopy(scores)
            changed['rows'][n][key][kind]['proposal'][field] = value
            with self.assertRaises(ValueError):
                study.summarize(**changed,source=source)
        del scores['rows'][n][key][kind]
        with self.assertRaises(ValueError):
            study.summarize(**scores,source=source)
