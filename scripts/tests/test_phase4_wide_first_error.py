"""First-stroke optical attribution must reproduce the sealed history without action credit."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_first_error as study
from phase4_wide_first_error import read,sha


class FirstStrokeError(unittest.TestCase):
    def test_signed_components(self):
        a = study.attribution
        def station(mm):
            return np.array([[-.001*mm,-.002,.1],[-.001*mm,.002,.1]])
        xyz = np.zeros((14,24,3))
        xyz[3,[9,14]] = station(3.)
        xyz[3,[11,12]] = station(3.05)
        view = dict(R=np.eye(3),t=np.zeros(3))
        obs = dict(valid=[False,True,True,False,False,False],
                   lifted=[None,station(1.9),station(3.9),None,None,None],
                   lips=a.project(station(3.15)),geometry_mm=3.25)
        result = a.explain(xyz,view,obs,3,3.25)
        self.assertEqual(result['segment'],[2,4])
        np.testing.assert_allclose([result[k] for k in study.PARTS],[.1,.05,.1,0.,0.],atol=1.e-12)
        self.assertAlmostEqual(sum(result[k] for k in study.PARTS),result['total'])
        with self.assertRaisesRegex((ValueError,AssertionError),'no unique match'):
            a.segment(dict(obs,valid=[False]*6),3.25)

    def test_paired_history(self):
        folder = study.HOME/study.ID
        plan,lock,report,data = (read(folder/(k+'.json')) for k in ('start','lock','summary','scores'))
        self.assertEqual(plan['study'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['pairs'],[list(x) for x in study.NAMES])
        self.assertEqual(plan['settings'],[list(x) for x in study.SETTINGS])
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(sha(folder/'summary.json'),
                         '215fa9e7b26abbf6b3dadb535774b31e1a92e1428e09f162a7e5fbcc8f697090')
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(report,dict(study.summary(data),scores=report['scores'],lock=report['lock']))
        self.assertNotIn('/'.join(study.MISSING),data)
        self.assertEqual([report[k] for k in ('pairs','missing','observations','matched')],[11,1,528,346])
        self.assertEqual(report['accepted'],19)
        self.assertEqual(report['covered'],2)
        self.assertEqual(report['ambiguous'],0)
        self.assertEqual(report['largest'],dict(stations=19))
        self.assertGreater(report['terms']['stations']['min'],1.)
        self.assertLess(report['terms']['front']['max'],-.8)
        self.assertEqual(report['restored'],dict(BELOW_CERT=19))
        self.assertFalse(report['new_families'] or report['authority'] or report['qualification'])
        self.assertTrue(all(name.endswith('/probe_1_0') for name in report['batches']))

    def test_no_missing_or_reclassified_cases(self):
        data = read(study.HOME/study.ID/'scores.json')
        for problem in ('interrupted','omitted','altered','extra','reclassified','reference','invented'):
            copy = deepcopy(data)
            good = next(r for v in copy.values() for r in v if r['accepted'])
            refused = next(r for v in copy.values() for r in v if not r['committed'])
            if problem=='interrupted':
                copy['/'.join(study.MISSING)] = []
            elif problem=='omitted':
                next(iter(copy.values())).pop()
            elif problem=='altered':
                good['components']['stations'] -= .01
            elif problem=='extra':
                refused['mm'] = 3.
            elif problem=='reclassified':
                refused['accepted'] = True
            elif problem=='reference':
                refused['committed'] = True
            else:
                good['interval'][0] -= .01
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                study.summary(copy)


if __name__=='__main__':
    unittest.main()
