"""Audit the full donor by recipient crossing without importing any live camera source."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_fourth_crossed as study
from phase4_fourth_crossed import HOME,ROOT,sha,read


class FourthCrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = HOME/study.ID
        cls.cfg = read(root/'start.json')
        cls.records = read(root/'scores.json')
        cls.summary = read(root/'summary.json')

    def test_crossover_archive(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'6ce647522cbb99dc17c1de83529cf3aba6f8b874433ce9db0b9502478266132f')
        self.assertEqual(sha(p/'scores.json'),self.summary['scores'])
        self.assertEqual(sha(p/'lock.json'),self.summary['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        for f,digest in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),digest)
        r = study.summarize(self.records,self.cfg)
        self.assertEqual(dict(r,lock=self.summary['lock'],scores=self.summary['scores']),self.summary)
        self.assertFalse(r['authority'] or r['qualification'] or r['independent_trials'])
        self.assertEqual(r['controls'],5)
        self.assertEqual(r['groups']['all']['crosses'],60)

    def test_references_require_the_full_return(self):
        for donor,blade in self.cfg['donors'].items():
            self.assertEqual(blade['step'],study.REST+52)
            row = deepcopy(self.records[donor]['probes'][donor])
            self.assertTrue(study.assess(row,True)['exact'])
            row['verified_ticks'] = study.REST
            with self.assertRaises(ValueError):
                study.assess(row,True)

    def test_missing_or_inconsistent_comparisons_are_not_accepted(self):
        for action in ('drop','prefix','width'):
            data = deepcopy(self.records)
            batch = next(iter(data.values()))['probes']
            row = next(iter(batch.values()))
            if action=='drop':
                batch.popitem()
            elif action=='prefix':
                row['prefix'] = 'invalid'
            else:
                next(iter(row['frames']['0'].values()))['action'] = 'missing'
            with self.assertRaises(ValueError):
                study.summarize(data,self.cfg)

    def test_crossing_checks_edge_identity_not_just_count(self):
        key = next(iter(self.cfg['donors']))
        row = deepcopy(self.records[key]['probes'][key])
        row.update(control=False,verified_ticks=study.REST)
        row['dead'][-1][1] += 1
        q = study.assess(row,False)
        self.assertFalse(q['exact'] or q['joint'])
        row['peak_slip'][1] = .15
        with self.assertRaises(ValueError):
            study.assess(row,False)

    def test_pre_closure_gate_and_post_opening_are_distinct(self):
        groups = self.summary['groups']
        for name,pre,contact,exact,joint in (('ordinary',4,20,19,19),('nominal',4,20,19,19),
                                              ('symmetric',0,10,10,0),('reserved',2,10,10,10)):
            v = groups[name]
            self.assertEqual([v[k] for k in ('pre','contact','exact','joint','after')],
                             [pre,contact,exact,joint,0])
        self.assertEqual(groups['all']['origins'],8)
        self.assertEqual(groups['reserved']['origins'],1)
        extra = []
        for key,batch in self.records.items():
            for source,r in batch['probes'].items():
                if r['dead']!=study.EXPECTED:
                    self.assertFalse(r['control'])
                    self.assertEqual(r['direct'],7)
                    self.assertEqual(set(map(tuple,r['dead']))-set(map(tuple,study.EXPECTED)),
                                     {(10,11),(11,34),(11,35)})
                    extra.append(source)
        self.assertEqual(extra,[study.CONTROL+'/probe_3_0']*2)
