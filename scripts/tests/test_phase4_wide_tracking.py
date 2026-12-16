"""Tracking diagnostics must preserve native decisions and compare exactly the same optical inputs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_tracking as study
from phase4_wide_tracking import read,sha,worker


class TrackingDiagnostics(unittest.TestCase):
    def test_origin_isolation(self):
        positions = np.array([[145,174],[161,183]])
        a,b = positions.copy()
        np.testing.assert_array_equal(worker.select(positions,'reference'),[a,a])
        np.testing.assert_array_equal(worker.select(positions,'current'),[b,b])
        np.testing.assert_array_equal(positions,[a,b])
        with self.assertRaises(ValueError):
            worker.select(positions,'best')
        s = study.MEASURE[0]
        event = dict(setting=list(s),digest='d',flags=['111111']*5,mm=3.0,interval=[2.9,3.1],
                     status='BELOW_CERT',reason=None)
        test = {k:dict(event=deepcopy(event),origins=[a.tolist(),a.tolist()],outside=0,consistent=12)
                for k in study.MODES}
        before = deepcopy(test['native'])
        row = study.compare(test,s,event,before)
        self.assertEqual(row[4:],[[4,0,12,1]]*3)
        for change in ('digest','origin','coverage','same','history'):
            bad = deepcopy(test)
            x = bad['reference']
            if change=='digest':
                x['event']['digest'] = 'X'
            elif change=='origin':
                x['origins'][0][0] += 1
            elif change=='coverage':
                x['outside'] = 1
            elif change=='same':
                x['consistent'] = 11
            else:
                bad['native']['event']['mm'] = 3.01
            with self.subTest(change=change),self.assertRaises(ValueError):
                study.compare(bad,s,event,before)

    def test_bilateral_support(self):
        for i in range(4):
            for mask in ('100010','001111'):
                flags = ['111111']*4
                flags[i] = mask
                event = dict(flags=flags,reason='missing_bilateral_entry_or_scale')
                self.assertEqual(study.stages(event),i)
                event['reason'] = None
                with self.assertRaises(ValueError):
                    study.stages(event)
        self.assertEqual(study.stages(dict(flags=['011100']*4,reason=None)),4)

    def test_sealed_replay(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['references'],[list(s) for s in worker.REFS])
        self.assertEqual(plan['measurements'],[list(s) for s in worker.MEASURE])
        self.assertEqual(plan['modes'],list(study.MODES))
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(report['matched'],1296)
        self.assertFalse(report['authority'] or report['new_families'] or report['qualification'])
        self.assertEqual(report['historical']['near'],129)
        self.assertEqual(report['historical']['slot2'],[20,0,0,0])
        self.assertEqual(report['historical']['hits'],[242,3,213,221])
        for slot in report['slots'].values():
            for mode in slot['modes'].values():
                self.assertEqual(mode['consistent']+mode['outside']+mode['cycle_failed'],12*324)
        for issue in ('length','outside','origin'):
            altered = deepcopy(rows)
            grid = altered[study.SLOTS[0]]
            if issue=='length':
                grid.pop()
            elif issue=='outside':
                grid[0][4][1] = 13
            else:
                grid[0][0] = 385
            with self.subTest(issue=issue),self.assertRaises(ValueError):
                study.summary(altered)
        self.assertEqual(sha(folder/'summary.json'),'e7972951d02b786332c52b15bcd0a20abd838543d43ea6bb7fde8fdfd31cec0c')
        self.assertEqual(report['complete'],dict(native=0,reference=0,current=0))
        second = report['slots'][study.SLOTS[1]]
        self.assertEqual(second['median_shift'],9.)
        self.assertEqual([second['modes'][m]['supported'] for m in study.MODES],[46,231,285])
        self.assertEqual([second['modes'][m]['hits'] for m in study.MODES],[3,0,16])


if __name__=='__main__':
    unittest.main()
