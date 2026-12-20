"""Offline verification from small receipts. No simulator, external archive or motion permission."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest


sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
from phase4_entrance_delay import (ID,HOME,ROOT,BASE,read,sha,SLOTS,SAMPLES,PAIRS,METHODS,
                                    motion,clock,summarize)

FOLDER = HOME/ID
PIN = 'c3660781df67096d52b55fe88c5fc0be132832297ea742461eabc3100a27c22d'


class EntranceDelayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(FOLDER/'start.json')
        cls.rows = read(FOLDER/'scores.json')
        cls.summary = read(FOLDER/'summary.json')
        cls.prior = read(HOME/BASE/'scores.json')

    def test_seals_and_enforced_horizon(self):
        self.assertEqual(sha(FOLDER/'summary.json'),PIN)
        self.assertEqual(self.cfg['parent'],sha(HOME/BASE/'summary.json'))
        self.assertEqual(self.cfg['clock'],sha(HOME/motion.ID/'summary.json'))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        data = json.dumps({n:r['input'] for n,r in self.rows.items()},allow_nan=False,indent=2)+'\n'
        self.assertEqual(read(FOLDER/'lock.json'),dict(start=sha(FOLDER/'start.json'),
                         predictions=sha256(data.encode()).hexdigest()))
        self.assertEqual(self.summary,dict(summarize(self.rows,self.cfg,self.prior),
                         scores=sha(FOLDER/'scores.json'),lock=sha(FOLDER/'lock.json')))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])
        self.assertEqual(SAMPLES[-3]-516,50)
        self.assertEqual(SAMPLES[-1]-SAMPLES[-3],53)

    def test_original_approach_duration(self):
        archive = read(HOME/motion.ID/'scores.json')
        self.assertEqual(clock(archive),10)
        first = archive[motion.NORMAL][SLOTS[0]]
        first['observations']['rows']['arrival']['step'] -= 1
        with self.assertRaises(ValueError):
            clock(archive)

    def test_retained_stops_and_early_proposals(self):
        self.assertEqual([self.summary[k] for k in ('origins','profiles','cases')],[3,12,4])
        for k in PAIRS:
            for m in METHODS:
                self.assertIsNone(self.rows[SLOTS[2]]['profiles'][k][m])
                self.assertEqual(self.summary['results'][k+'_'+m]['tested'],3)
        for key in ('pose','clock','support'):
            rows = deepcopy(self.rows)
            first = rows[SLOTS[0]]
            v = first['profiles']['late']['minimum']['raw']
            if key=='pose':
                first['input']['late']['poses']['minimum'][0] += .01
            elif key=='clock':
                del v['frames']['566']
            else:
                v['frames']['484']['full']['mm'] += .1
            with self.assertRaises(ValueError):
                summarize(rows,self.cfg,self.prior)

    def test_unchanged_cut_sets_despite_extra_hold(self):
        stats = self.summary['results']
        self.assertEqual([stats[k]['exact'] for k in stats],[2,2,2,3])
        self.assertEqual([stats[k]['joint'] for k in stats],[1,2,1,2])
        for k in PAIRS:
            for m in METHODS:
                s = stats[k+'_'+m]
                self.assertEqual((s['won'],s['lost'],s['alarms'],s['joint_local']),(0,0,0,0))
                for n,r in self.rows.items():
                    item = r['profiles'][k][m]
                    if item is not None:
                        old = self.prior[n]['profiles'][k][m]
                        self.assertEqual(item['raw']['dead'],old['raw']['dead'])
                        self.assertEqual(item['grade'],old['grade'])
                        self.assertEqual(item['raw']['end'],619)


if __name__=='__main__':
    unittest.main()
