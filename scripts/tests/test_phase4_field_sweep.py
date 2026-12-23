"""A frozen sweep cannot replace execution and must keep the unchanged endpoint as the primary test."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_sweep as study
from phase4_field_sweep import HOME,ROOT,read,sha

PIN = '3b91c12dbc8bc821970fed0b761141a2cbfa032868f3a05d5fa634c2d66a6208'
D = HOME/study.ID
P = HOME/study.source.ID


class FrozenPlacement(unittest.TestCase):
    def test_pins_and_primary(self):
        self.assertEqual(sha(D/'summary.json'),PIN)
        cfg = read(D/'start.json')
        self.assertEqual(cfg['parent'],sha(P/'summary.json'))
        self.assertEqual(cfg['source'],sha(P/'lock.json'))
        for name,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/name),h,name)
        data = read(D/'scores.json')
        results = data.pop('results')
        text = json.dumps(data,indent=2,allow_nan=False)+'\n'
        self.assertEqual(read(D/'lock.json'),dict(start=sha(D/'start.json'),
                                                  predictions=sha256(text.encode()).hexdigest()))
        report = study.summarize(data['rows'],results)
        self.assertEqual(read(D/'summary.json'),dict(report,parent=cfg['parent'],lock=sha(D/'lock.json'),
                                                     scores=sha(D/'scores.json')))
        self.assertFalse(report['independent_trials'] or report['authority'] or report['qualification']
                         or report['executed_third'])
        prior = read(P/'scores.json')['rows']
        for n,plan in data['rows'].items():
            r = prior[n]['reservation']
            if plan is None:
                self.assertFalse(r and r['proposal'])
                continue
            self.assertEqual(plan['q'],r['proposal']['start_q'])
            self.assertEqual(plan['end_q'],r['proposal']['end_q'])
            self.assertEqual(plan['digests'],r['proposal']['digests'])
            self.assertEqual(plan['ticks'],[387,388])

    def test_alternatives_do_not_change_credit(self):
        data = read(D/'scores.json')
        rows,results = data['rows'],data['results']
        n = next(k for k,p in rows.items() if p)
        for key in ('tick','shift','lost'):
            other = deepcopy(results)
            second = other[n][1]
            if key=='tick':
                second['tick'] -= 1
            elif key=='shift':
                second['trials'].reverse()
            else:
                second['trials'][0].update(exact=True,lost=15)
            with self.assertRaises(ValueError):
                study.summarize(rows,other)
        original = study.summarize(rows,results)['counts']['exact_both']
        for group in results.values():
            for snapshot in group or []:
                for item in snapshot['trials'][1:]:
                    item['exact'] = False
        now = study.summarize(rows,results)['counts']
        self.assertEqual(original,now['exact_both'])
        self.assertEqual(now['exact_shifted'],0)
