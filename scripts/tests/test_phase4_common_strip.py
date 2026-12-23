"""Shadow-only common strip evidence and fail-closed gates, without the F drive."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_common_strip_audit as baseline
from phase4_common_strip_audit import HOME,ROOT,eye,sha,read
import phase4_strip_transfer as transfer

P = HOME/baseline.ID


def inspect_receipt(test,p,pin):
    test.assertEqual(sha(p/'summary.json'),pin)
    cfg = read(p/'start.json')
    for k,h in cfg['inputs'].items():
        test.assertEqual(sha(ROOT/k),h,k)
    x = read(p/'scores.json')
    items = [{k:r[k] for k in ('group','slot','index','observation')} for r in x['records']]
    payload = dict(witness=x['witness'],records=items) if 'witness' in x else items
    h = sha256((json.dumps(payload,indent=2,allow_nan=False)+'\n').encode()).hexdigest()
    test.assertEqual(read(p/'lock.json'),dict(start=sha(p/'start.json'),predictions=h))
    test.assertFalse(cfg['qualification'] or cfg['authority'] or cfg['independent_trials'])
    return x['records']


class CommonStripTests(unittest.TestCase):
    def test_history(self):
        rows = inspect_receipt(self,P,'eb8f2eddca9539f3d50ee4fe41e630d3fbe0e7931e12630be1a0da721202a8cd')
        result = baseline.summarize(rows)
        self.assertEqual(read(P/'summary.json'),dict(result,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')))
        h,b = result['results'].values()
        self.assertEqual((h['total'],h['alone_incorrect'],h['proposed']),(218,6,0))
        self.assertEqual((b['total'],b['eligible'],b['proposed']),(12,1,0))
        item, = [r['observation'] for r in rows if r['observation']['decision']['eligible']]
        self.assertEqual([j for j,a,b in item['reasons'] if b=='metal'],[5,6,7])
        self.assertEqual(sum(x['primary']['usable'] for x in item['samples']),1)

    def test_no_replacing_valid_or_conflicting_observations(self):
        records = read(P/'scores.json')['records']
        row = next(r['observation'] for r in records if r['observation']['decision']['supported'])
        t = deepcopy(row['reference'])
        samples = row['samples']
        for k in ('guarded','corner','chord'):
            t[k]['action'] = 'missing'
        def run(hd='missing',wide='inward',subset=samples):
            return eye.screen(hd,t,subset,wide)['candidate']
        self.assertTrue(run())
        self.assertFalse(run(subset=samples[:1]))
        for hd in ('in_band','overstretch_veto','dispersion','would_pull'):
            self.assertFalse(run(hd=hd))
        for label in ('unpaired','quiet','unresolved','outward'):
            self.assertFalse(run(wide=label))
        t['corner']['action'] = 'in_band'
        self.assertFalse(run())
        t['corner']['action'] = 'missing'
        t['jaw']['valid'] = False
        self.assertFalse(run())

    def test_transfer_to_fresh_shutters(self):
        p = HOME/transfer.ID
        rows = inspect_receipt(self,p,'66e37ac69e0291d47ea4bd4817aa1c09b84a25c0ff79e790c532f4cad06cae4d')
        a = HOME/transfer.live.ID/'audit'
        result = transfer.summarize(rows,read(a/'scores.json'))
        self.assertEqual(sha(a/'lock.json'),read(p/'scores.json')['witness'])
        self.assertEqual(read(p/'summary.json'),dict(result,verification=sha(a/'summary.json'),
                         lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertEqual((len(rows),result['results']['after_motion']['proposed']),(15,0))
        self.assertTrue(all(r['physical']==['would_pull']*3 for r in result['terminal'].values()))
        rows[-1]['observation']['images'].reverse()
        with self.assertRaises(ValueError):
            transfer.summarize(rows,read(a/'scores.json'))
