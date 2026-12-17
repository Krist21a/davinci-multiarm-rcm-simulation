"""Check independent segment projection, signed decomposition and veto semantics."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_frontier_trace as study
from phase4_frontier_trace import read,sha


def observation(x,dx,mm):
    return dict(lips=[[x,1],[x,-1]],target=[x,0],stations=[0,1,2],uv=[[dx,0],[dx+10,0],[dx+20,0]],
                depth=[.1]*3,mm=mm,lateral=0.)


class FrontierTrace(unittest.TestCase):
    def test_attribution_independent_of_order(self):
        before = observation(15.,0.,3.)
        after = observation(18.,1.,3.4)
        parts = study.attribute(before,after)
        self.assertEqual(parts['segment']['stations'],[1,2])
        self.assertAlmostEqual(parts['frontier_mm'],.6)
        self.assertAlmostEqual(parts['stations_mm'],-.2)
        inverse = study.attribute(after,before)
        for k in ('delta_mm','frontier_mm','stations_mm'):
            self.assertAlmostEqual(parts[k],-inverse[k])
        for key,value in (('lips',[[18.,1],[18.,-1]]),('mm',3.02),('depth',[.1,0.,.1]),('stations',[1,1,2])):
            with self.assertRaises(ValueError):
                study.segment(dict(before,**{key:value}))

    def test_perspective(self):
        chart = dict(uv=[[2.,3.],[12.,3.]],stations=[1,2],depth=[.1,.2])
        mm,lateral,fraction = study.project(chart,[7.,4.])
        self.assertAlmostEqual(mm,2.+2./3.)
        self.assertEqual((lateral,fraction),(1.,.5))

    def test_actual_conflict_uses_midpoint(self):
        record = dict(wide=dict(s_hat_mm=3.7),work=dict(mm=3.15,post_mm=3.03),
                      narrow=dict(result=dict(mm=2.92,bounds_mm=[2.1,3.2])))
        r = study.comparison(record)
        self.assertTrue(r['conflict'])
        self.assertAlmostEqual(r['max_gap'],1.05)
        record['narrow']['result']['bounds_mm'] = [2.8,3.3]
        self.assertFalse(study.comparison(record)['conflict'])
        record['work']['post_mm'] = 2.81
        self.assertTrue(study.comparison(record)['conflict'])

    def test_trace_archive(self):
        folder = study.HOME/study.ID
        plan,lock,data,r = (read(folder/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(folder/'summary.json'),'6f8a7a4268b3a55093156af84041e13da3e927cc3aafe06822c93a73a98669df')
        self.assertEqual(plan['source'],sha(study.BASE/'audit/summary.json'))
        self.assertEqual(plan['names'],[list(p) for p in study.NAMES])
        self.assertEqual(plan['missing'],[list(p) for p in study.MISSING])
        for f,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        self.assertEqual(r,dict(study.summarize(data),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
        self.assertFalse(r['qualification'] or r['authority'] or r['new_families'])
        self.assertEqual((r['traced'],r['missing']),(22,2))
        self.assertEqual(r['conflicts'],[r['largest_change']])
        self.assertEqual(r['largest_change'],study.live.ID+'/probe_1_0')
        for key,item in data.items():
            k,n = key.split('/')
            q = read(study.HOME/k/'audit/scores.json')[n]['second']
            if item is None:
                self.assertIsNone(q)
                continue
            self.assertEqual(item['trace']['origin'],[185,193 if key in r['conflicts'] else 197])
            self.assertEqual(item['trace']['mm'],q['wide_mm'])
            self.assertEqual((item['refusal'],item['accepted']),(q['refusal'],q['accepted']))
            self.assertAlmostEqual(item['comparison']['narrow_midpoint'],sum(q['bounds_mm'])/2.)
        for key in ('frontier_mm','stations_mm','delta_mm'):
            corrupted = deepcopy(data)
            corrupted[r['largest_change']][key] += .1
            with self.assertRaises(ValueError):
                study.summarize(corrupted)
        data.popitem()
        with self.assertRaises(ValueError):
            study.summarize(data)


if __name__=='__main__':
    unittest.main()
