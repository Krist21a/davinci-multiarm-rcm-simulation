"""Causal split hypotheses and matched mechanics only. No promotion of refused histories."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_optical_split_audit as study
from phase4_optical_split_audit import reader,HOME,read,sha


def sample(v):
    return dict(mode='transverse',measurement=dict(action='would_pull',usable=True,rows=[4,5,6],
                pair=[1,14],ref_mm=[12.]*3,cur_mm=[12.-v]*3,e_out_mm=v))


class SplitTests(unittest.TestCase):
    def test_causal_and_constant_total(self):
        full = dict.fromkeys(reader.SOURCES,.50)
        for k,(left,right) in reader.SPLITS.items():
            self.assertAlmostEqual(left+right,.5)
            self.assertLessEqual(max(left,right),.30)
            y = reader.forecast(sample(left),True,full)
            self.assertEqual(y['choice'],k)
            self.assertFalse(y['authority'])
        self.assertEqual(len(study.profiles()),15)
        self.assertEqual(study.profiles()['right_0_0'],[0,-100])
        self.assertEqual(study.profiles()['left_0_0'],[-100,0])
        self.assertEqual(study.profiles()['even_0_0'],[-50,-50])

    def test_retain_conflicts_missing_and_ties(self):
        x = sample(.20)
        full = dict.fromkeys(reader.SOURCES,.50)
        self.assertIsNone(reader.forecast(x,False,full))
        self.assertIsNone(reader.forecast(dict(x,mode='conflict'),True,full))
        self.assertIsNone(reader.forecast(x,True,dict(full,wide_outline=None)))
        self.assertIsNone(reader.forecast(x,True,dict(full,wide_outline=.10)))
        self.assertIsNone(reader.forecast(x,True,dict(full,wide_outline=.70))['choice'])
        x['measurement']['action'] = 'overstretch_veto'
        self.assertIsNone(reader.forecast(x,True,full))

    def test_exclude_rejected_profiles_from_adaptive_comparison(self):
        def result(ok):
            return dict(before=True,after=ok,alarms=[],exact=True)
        a = sample(.20)
        values = dict.fromkeys(reader.SOURCES,.50)
        rows = {}
        for i,n in enumerate(study.run.SLOTS):
            allowed = i!=0
            forecast = reader.forecast(a,allowed,values)
            rows[n] = dict(a,origin=i,paired=allowed,global_mm=values,forecast=forecast,
                           profiles={k:result(k!='left_0_0') for k in study.profiles()})
        s = study.summarize(rows)
        self.assertEqual(s['fixed']['right']['n'],4)
        self.assertEqual(s['adaptive']['n'],3)
        self.assertEqual(s['adaptive']['nominal'],0)
        self.assertEqual(s['common']['right']['nominal'],3)
        self.assertEqual(len(s['losses']),3)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])

    def test_replay_retains_baseline_and_counts_cut_identity(self):
        p = HOME/study.ID
        rows = read(p/'scores.json')
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        for k,v in study.summarize(rows).items():
            self.assertEqual(s[k],v)
        self.assertEqual(s['profiles'],60)
        self.assertEqual(s['adaptive']['origins'],2)
        self.assertEqual(s['adaptive']['wrong_cut'],5)
        self.assertEqual(s['common']['right']['wrong_cut'],0)
        self.assertNotIn(study.run.SLOTS[0],s['selected'])
        base = read(HOME/study.control.ID/'scores.json')
        for n,q in rows.items():
            for a,b in study.CORNERS:
                key = 'right' if a==b==0 else f'corner_{a}_{b}'
                self.assertEqual(q['profiles'][f'right_{a}_{b}'],base[n]['profiles'][key])
        wrong = rows[study.run.SLOTS[1]]['profiles']['left_0_0']
        self.assertTrue(wrong['before'] and wrong['after'])
        self.assertEqual(wrong['direct'],7)
        self.assertFalse(study.passed(wrong))


if __name__=='__main__':
    unittest.main()
