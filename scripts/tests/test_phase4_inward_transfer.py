"""Only distinct optical inputs enter the transfer denominator."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_inward_transfer_v2 as retry
from phase4_inward_transfer import HOME,ROOT,read,sha,PINS,summarize,previous,original

P = HOME/retry.ID
PIN = 'f685d9313231e4e0f36bbf325fccccb2b07ac9a74e32a5604c11ff48214e5738'


class TransferTests(unittest.TestCase):
    def test_bindings(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(cfg['id'],retry.ID)
        self.assertEqual(cfg['source'],sha(HOME/original.ID/'summary.json'))
        self.assertEqual(cfg['groups'],PINS)
        for g,h in PINS.items():
            self.assertEqual(sha(HOME/g/'lock.json'),h,g)
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        records = read(P/'scores.json')
        records.pop('truth')
        h = sha256((json.dumps(records,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))

    def test_grade_and_duplicates(self):
        data = read(P/'scores.json')
        truth = data.pop('truth')
        s = summarize(data,truth)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertEqual((s['pairs'],s['prior'],s['unique'],s['new_states']),(302,285,11,7))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for ids in (list(next(iter(previous()))),data['records'][1]['images']):
            x = deepcopy(data)
            x['records'][0]['images'] = ids
            with self.assertRaises(ValueError):
                summarize(x,truth)
        truth[0].clear()
        with self.assertRaises(ValueError):
            summarize(data,truth)
