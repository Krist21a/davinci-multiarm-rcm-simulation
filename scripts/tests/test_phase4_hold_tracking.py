"""Keep the native tracker failure, the projection comparison and the full denominators."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_hold_tracking as study
import phase4_hold_drift as drift
from phase4_hold_tracking import read,sha


class NativeTracking(unittest.TestCase):
    def test_motion_and_absolute_error_are_separate(self):
        origin = np.array([96.,110.])
        point = origin+[1.,0.]
        old = origin+[5.,0.]
        current = point+[1.,0.]
        transported = point+[5.,0.]
        item = drift.compare(old,current,transported,origin,point)
        self.assertEqual(item['closer'],'peak')
        self.assertEqual((item['peak_motion'],item['flow_motion'],item['separation']),(4.,0.,4.))
        self.assertIsNone(drift.compare(old,None,transported,origin,point))
        self.assertEqual(drift.compare(old,current,current,origin,point)['closer'],'tie')
        self.assertEqual(drift.compare(old,transported,current,origin,point)['closer'],'flow')
        with self.assertRaises(ValueError):
            drift.compare(old,np.array([np.nan,0.]),transported,origin,point)

    def archive(self,module):
        folder = ROOT/'validation/task'/module.ID
        plan,seal,report,stats = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'start.json'),seal['start'])
        self.assertEqual(sha(folder/'lock.json'),stats['lock'])
        self.assertEqual(sha(folder/'scores.json'),stats['scores'])
        self.assertEqual(len(seal['files']),4)
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in module.summarize(report).items():
            self.assertEqual(stats[k],v,k)
        self.assertFalse(stats['authority'] or stats['qualification'] or stats['online'] or stats['new_families'])
        return plan,report,stats

    def test_all_native_photos_and_early_stops(self):
        plan,report,stats = self.archive(study)
        self.assertEqual(sha(drift.HOME/'summary.json'),drift.PIN)
        self.assertEqual(sha(study.HOME/'summary.json'),plan['parent'])
        old = read(study.HOME/'scores.json')
        for name,items in report.items():
            for tag,current in items[0].items():
                original = old[name]['rows'][tag]
                for k in ('action','error','mad','rows'):
                    self.assertEqual(original[k],current[k])
                if tag!='arrival':
                    self.assertEqual(current['flow']['surviving']['depth'],original['by_column'])
        baseline = stats['settings'][0]
        self.assertEqual(baseline['counts'],[4,4,0,0,0,0,4])
        self.assertEqual(baseline['continuing'],[4,4,0,0,0,0,0])
        self.assertEqual([v[2] for v in baseline['columns'].values()],[64,64,64,0,0])
        self.assertEqual([v[1] for v in baseline['columns'].values()],[16,16,0,0,0])
        self.assertEqual(len(stats['settings']),12)
        for v in stats['settings']:
            self.assertFalse(v['passed'] or v['late'] or any(v['counts'][2:6]))
        report[study.live.SLOTS[0]][0]['near']['continuing'] = True
        report[study.live.SLOTS[0]][0]['verify']['continuing'] = False
        report[study.live.SLOTS[0]][0]['adjusted']['continuing'] = True
        with self.assertRaises(ValueError):
            study.summarize(report)

    def test_independent_coordinates(self):
        plan,report,stats = self.archive(drift)
        self.assertEqual(plan['previous'],drift.PIN)
        self.assertEqual(sha(study.live.HOME/drift.ID/'summary.json'),
                         'beb88f7bd89fe160d27547696a106d15320c751cd9be321771a71b7134d32e79')
        self.assertTrue(stats['reproduced'])
        near = stats['near']
        self.assertEqual((near['total'],near['disagree'],near['common'],near['accepted']),(64,64,64,0))
        self.assertEqual(stats['remote']['total'],32)
        self.assertGreater(near['min_median_max_px']['separation'][0],4.)
        self.assertEqual(sum(near['closer'].values()),64)
        self.assertEqual(near['closer']['flow'],64)
        self.assertLess(near['min_median_max_px']['motion'][-1],.053)
        self.assertGreater(near['min_median_max_px']['peak'][0],9.)
        self.assertLess(stats['remote']['min_median_max_px']['separation'][-1],1.)
        del report[study.live.SLOTS[0]]['adjusted']
        with self.assertRaises(ValueError):
            drift.summarize(report)


if __name__=='__main__':
    unittest.main()
