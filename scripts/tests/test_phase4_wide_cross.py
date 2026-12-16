"""No trial-specific exposure choices or loss of references in the cross check."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_cross as study
import score_phase4_wide_cross as corrected
from phase4_wide_cross import read,sha,worker


class CrossGrid(unittest.TestCase):
    def test_reference_intersection(self):
        history = [[dict(status='UNKNOWN') for s in worker.REFS] for i in range(4)]
        with self.assertRaises(ValueError):
            worker.shared(history[:3])
        for i in range(4):
            history[i][0]['status'] = 'UNCUT'
            history[i][1+i]['status'] = 'UNCUT'
        self.assertEqual(worker.shared(history),[worker.REFS[0]])
        history[2][0]['status'] = 'BELOW_CERT'
        self.assertEqual(worker.shared(history),[])
        self.assertEqual(len(set(worker.REFS)),893)
        self.assertEqual(len(set(worker.MEASURE)),108)
        self.assertTrue(set(worker.MEASURE)<=set(study.parent.SETTINGS))

    def test_rank_axes(self):
        pair = ((.60,.20),(.50,.20))
        adj = list(study.neighbors(pair))
        self.assertEqual(len(set(adj)),8)
        for ref,post in adj:
            self.assertEqual(sum(a!=b for a,b in zip(ref+post,pair[0]+pair[1],strict=True)),1)
        self.assertNotIn(pair,adj)

    def test_proof(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['group'],study.TRAIN)
        self.assertEqual(plan['references'],[list(s) for s in worker.REFS])
        self.assertEqual(plan['measurements'],[list(s) for s in worker.MEASURE])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        for k,v in corrected.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(report['matched'],456)
        self.assertEqual(report['pairs'],len(report['shared'])*len(worker.MEASURE))
        self.assertEqual(report['pairs'],sum(report['histogram'].values()))
        self.assertFalse(report['authority'] or report['new_families'] or report['qualification'])
        for problem in ('missing','removed','unknown','control','reordered'):
            tampered = deepcopy(rows)
            r = tampered[study.SLOTS[0]]
            if problem=='missing':
                r['cross'][0]['events'].pop()
            elif problem=='removed':
                r['cross'].pop()
            elif problem=='unknown':
                r['accepted'] = '0'*len(worker.REFS)
            elif problem=='control':
                r['matched'] -= 1
            else:
                r['cross'][0]['reference'] = [0.,0.]
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                corrected.summary(tampered)
        fix = read(folder/'score-source.json')
        self.assertEqual(sha(ROOT/fix['source']),fix['sha256'])
        self.assertEqual(fix['lock'],corrected.PIN)
        self.assertEqual(report['lock'],corrected.PIN)
        self.assertEqual(fix['controls'],[list(s) for s in study.parent.worker.FACTORS])
        self.assertFalse(hasattr(worker,'FACTORS'))
        self.assertEqual(len(report['shared']),22)
        self.assertEqual(report['pairs'],2376)
        self.assertEqual(sha(folder/'summary.json'),'3a23fbf7ea42baa281043284b42a8812ead494319deeec88c35fc8b926c5f6c3')
        self.assertIsNone(report['selection'])
        self.assertEqual(report['histogram']['3'],129)
        shared = [[study.parent.hit(e) for point in r['cross'] for e in point['events']]
                  for r in rows.values()]
        self.assertEqual([sum(path) for path in shared],[242,3,213,221])
        for hits in zip(*shared,strict=True):
            if hits[1]:
                self.assertEqual(sum(hits),1)


if __name__=='__main__':
    unittest.main()
