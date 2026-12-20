"""Matched frozen-closure counterfactuals are diagnostic only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_reacquire_cut as cut
from phase4_reacquire_cut import ROOT,HOME,SLOTS,read,sha,trial,WINDOWS,METHODS,EXPECTED

BASE = HOME/cut.ID
OBS = HOME/trial.ID/'audit'
PIN = 'f67efd7d243bf5f65a69eee1d89631f890e0084179397d8c616271e60b48f09e'


class ReacquisitionCutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.rows = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')
        cls.images = read(OBS/'scores.json')

    def test_sealed_comparison(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.cfg['optical'],sha(OBS/'lock.json'))
        self.assertEqual(self.cfg['physical'],sha(OBS.parent/'lock.json'))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        raw = json.dumps({n:r['input'] for n,r in self.rows.items()},allow_nan=False,indent=2)+'\n'
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),
            predictions=sha256(raw.encode()).hexdigest()))
        self.assertEqual(self.summary,dict(cut.summarize(self.rows,self.cfg),lock=sha(BASE/'lock.json'),
                         scores=sha(BASE/'scores.json'),audit=sha(OBS/'summary.json')))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_pair_identity_and_temporal_isolation(self):
        for n,row in self.rows.items():
            images = self.images[n]['observation']
            self.assertEqual(row['input']['control']['poses']['recorded'],
                             row['input']['recovered']['poses']['recorded'])
            for key,ticks in WINDOWS.items():
                first = images['control'] if key=='control' else images['observed'][0]
                x = row['input'][key]
                self.assertEqual(x['ticks'],list(ticks[:2]))
                self.assertEqual(x['digests'],first['geometry']['images'])
                self.assertEqual(x['normal'],first['normal'])
                self.assertFalse(x['authority'])
                for m in METHODS[1:]:
                    self.assertEqual(x['poses'][m],first['geometry']['plans'].get(m,{}).get('end_q'))
                if key=='recovered':
                    for item in row['profiles'][key].values():
                        if item is not None:
                            for t,spans in self.images[n]['spans'].items():
                                for site,v in spans.items():
                                    point = item['raw']['frames'][t][site]
                                    self.assertAlmostEqual(point['mm'],v['mm'],places=7)
                                    self.assertEqual(point['action'],v['action'])

    def test_topology_requires_exact_set_and_count(self):
        raw = self.rows[SLOTS[0]]['profiles']['control']['recorded']['raw']
        self.assertEqual(raw['dead'],EXPECTED)
        for bad in (dict(raw,direct=7),dict(raw,dead=EXPECTED[1:]),
                    dict(raw,dead=[[10,11],*EXPECTED])):
            with self.assertRaises(ValueError):
                cut.criterion('control','recorded',bad)
            status = cut.criterion('control','absolute',dict(bad,limit=405))
            self.assertFalse(status['exact'] or status['joint'])

    def test_spans_contacts_and_prefix_cannot_be_waived(self):
        raw = self.rows[SLOTS[0]]['profiles']['control']['recorded']['raw']
        for tick,site in [('354','left'),('405','right'),('458','full')]:
            z = deepcopy(raw)
            z['frames'][tick][site]['action'] = 'would_pull'
            self.assertFalse(cut.criterion('control','recorded',z)['joint'])
        for bad in (dict(raw,error_mm=1.e-6),dict(raw,min_deep=1),dict(raw,min_kept=2),
                    dict(raw,max_slip_mm=.15),dict(raw,end=457)):
            with self.assertRaises(ValueError):
                cut.criterion('control','recorded',bad)
        for change in ('authority','grade','clock'):
            rows = deepcopy(self.rows)
            r = rows[SLOTS[0]]
            if change=='authority':
                r['input']['recovered']['authority'] = True
            elif change=='clock':
                r['input']['recovered']['ticks'] = [499,500]
            else:
                r['profiles']['control']['recorded']['grade']['exact'] = False
            with self.assertRaises(ValueError):
                cut.summarize(rows,self.cfg)

    def test_outcomes_include_denials(self):
        self.assertEqual(self.summary['profiles'],29)
        self.assertEqual(len(set(x['origin'] for x in self.rows.values())),3)
        control,recovered = (self.summary['results'][k] for k in WINDOWS)
        for m in METHODS:
            self.assertEqual(control[m]['joint'],4)
            s = recovered[m]
            self.assertEqual(s['tested'],4 if m=='recorded' else 3)
            self.assertEqual(s['joint'],2 if m=='recorded' else 1)
            self.assertEqual((s['extra'],s['missing'],s['alarm'],s['joint_with_first_support']),(1,0,0,0))
            damage = self.rows[SLOTS[1]]['profiles']['recovered'][m]['raw']['dead']
            self.assertEqual([e for e in damage if e not in EXPECTED],[[10,11],[11,34],[11,35]])


if __name__=='__main__':
    unittest.main()
