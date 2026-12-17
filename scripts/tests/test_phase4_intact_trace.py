"""The depth estimator must leave a distant or discontinuous sample untouched."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_intact_trace as study
from phase4_intact_trace import read,sha


class IntactTrace(unittest.TestCase):
    def test_neighbours(self):
        patch = dict(pixel=[4,6],labels=[[0]*3 for _ in range(3)],
                     rgb=[[[16,16,16]]*3 for _ in range(3)],
                     depth=[[.123]*3 for _ in range(3)])
        patch['depth'][1][1] = .21
        patch['after'] = deepcopy(patch['depth'])
        ray = dict(pixel=[4,6],sample=[408,326],label=0,measured=.21,expected=.123,allowed=False)
        result = study.local_evidence(ray,patch)
        self.assertAlmostEqual(result['residual_mm'],87.)
        self.assertEqual(result['change_mm'],0.)
        self.assertFalse(result['gates']['near'] or result['gates']['span'])
        patch['after'][1][1] += .0001
        with self.assertRaises(ValueError):
            study.local_evidence(dict(ray,measured=patch['after'][1][1]),patch)

    def test_archive(self):
        root = study.HOME/study.ID
        plan,lock,scores,report = (read(root/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(root/'summary.json'),'3878a4e18160dcf2897b1d8226b2c70a4926daecf38f4e55d99a1e108f599558')
        self.assertEqual(plan['seeds'],list(range(4241016,4241024)))
        self.assertEqual(sha(root/'start.json'),lock['start'])
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(report,dict(study.summarize(scores),lock=sha(root/'lock.json'),scores=sha(root/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        for k,v in dict(frames=8,before=7,after=7,failed=1,paths=98,adjusted=14,matched=8).items():
            self.assertEqual(report[k],v)
        for m in study.STUDIES:
            audit = read(study.HOME/m.ID/'audit/scores.json')
            for name,row in scores[m.ID].items():
                q = audit[name]['binding']
                self.assertEqual((row['live'],row['reason']),(q['wide']=='UNCUT',q['reason']))
        row = scores[study.current.ID][study.SLOTS[-1]]
        self.assertFalse(row['live'])
        self.assertEqual(row['after']['witness'],'centerline')
        point, = row['failed']
        self.assertEqual(point['sample'],[637,473])
        self.assertEqual(point['change_mm'],0.)
        self.assertGreater(point['residual_mm'],90.)
        self.assertEqual(point['gates'],dict(interior=True,zero=True,color=False,near=False,span=False))
        point['sample'] = [636,473]
        with self.assertRaises(ValueError):
            study.summarize(scores)


if __name__=='__main__':
    unittest.main()
