"""Replay the station-wide fixed-response comparison from the small receipts."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_station_response as light
from phase4_station_response import read,sha,INDICES,SLOTS,ROLES,SETTINGS

OUT = light.HOME/light.ID
BASE = light.PRIOR/'observer'


class StationResponse(unittest.TestCase):
    def test_protocol(self):
        plan,lock,summary = [read(OUT/(s+'.json')) for s in ('start','lock','summary')]
        previous = read(BASE/'summary.json')
        self.assertEqual(plan['prior'],light.PIN)
        self.assertEqual(sha(BASE/'summary.json'),light.PIN)
        self.assertEqual(plan['motion'],sha(light.PRIOR/'lock.json'))
        self.assertEqual(plan['mechanics'],sha(BASE/'physical.json'))
        self.assertTrue(previous['physical'])
        self.assertFalse(previous['passed'])
        self.assertEqual(plan['indices'],[i for i,g in enumerate(previous['stations'])
                                          if g['complete']==3 or g['paired']==3])
        self.assertEqual(plan['indices'],INDICES)
        self.assertEqual(plan['poses'],[previous['stations'][i]['pose'] for i in INDICES])
        self.assertEqual(plan['slots'],SLOTS)
        self.assertEqual(plan['settings'],SETTINGS)
        self.assertEqual(SETTINGS[0],dict(gain=1.,balance=[1.,1.,1.]))
        self.assertEqual(lock['start'],sha(OUT/'start.json'))
        self.assertEqual(list(lock['files']),[n+'.json' for n in SLOTS])
        self.assertEqual(summary['lock'],sha(OUT/'lock.json'))
        self.assertEqual(summary['scores'],sha(OUT/'scores.json'))
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)

    def test_reproduce_native_results_and_all_fixed_groups(self):
        scores = read(OUT/'scores.json')
        original = read(BASE/'scores.json')
        stats = light.summarize(scores)
        summary = read(OUT/'summary.json')
        for k,v in stats.items():
            self.assertEqual(summary[k],v,k)
        self.assertEqual((stats['holds'],stats['controls'],stats['paired_reads']),(1152,144,144))
        self.assertFalse(stats['online'] or stats['qualification'] or stats['authority'] or stats['new_families'])
        self.assertEqual([(g['index'],g['response']) for g in stats['groups']],
                         [(i,j) for i in INDICES for j in range(len(SETTINGS))])
        for i in map(str,INDICES):
            for name in SLOTS:
                prior = original[i][name]
                for j,r in enumerate(scores[name][i]):
                    self.assertEqual(list(r['rows']),list(ROLES))
                    self.assertIsNotNone(r['control_ms'])
                    for key in ('narrow','narrow_ok','wall','prefix'):
                        self.assertEqual(r['entry'][key],prior['entry'][key])
                    if j==0:
                        for key in ('wide','wide_ok','reason'):
                            self.assertEqual(r['entry'][key],prior['entry'][key])
                        for t,event in r['rows'].items():
                            for k,v in event.items():
                                if k!='ms':
                                    self.assertEqual(v,prior['rows'][t][k])
                    for key,v in light.audit.series(r['rows']).items():
                        self.assertEqual(r[key],v)

    def test_reject_dropped_or_reordered_series(self):
        scores = read(OUT/'scores.json')
        bad = deepcopy(scores)
        bad[SLOTS[0]][str(INDICES[0])].pop()
        for item in (bad,dict(reversed(scores.items()))):
            with self.assertRaisesRegex((ValueError,RuntimeError,AssertionError),'missing series'):
                light.summarize(item)


if __name__=='__main__':
    unittest.main()
