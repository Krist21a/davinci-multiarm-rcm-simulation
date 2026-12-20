"""Offline replay, missing images and optical evidence integrity for paired warnings."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_bilateral_warning_audit as study
from phase4_bilateral_warning_audit import HOME,ROOT,read,sha,fixed,warning


def replay(samples):
    return warning.evidence(samples,fixed.RADII,fixed.LIMITS)


class WarningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = HOME/study.ID
        cls.rows = read(cls.p/'scores.json')['records']

    def probe(self,n):
        return [deepcopy(x['sample']) for x in self.rows if x['group']==study.TARGET
                and x['slot']==f'probe_{n}_0']

    def test_active_vetoes_and_prior_missing(self):
        for i,expected in enumerate(('would_pull','in_band')):
            data = self.probe(i)
            y = replay(data)[-1]
            self.assertEqual(y['recorded'],'unknown')
            self.assertEqual(y['bilateral'],expected)
            self.assertFalse(y['authority'])
            for key in ('joint','transverse','spatial'):
                bad = deepcopy(data)
                bad[-1][key] = 'unknown'
                self.assertEqual(replay(bad)[-1]['bilateral'],'unknown')
            data[-1]['pair'] = None
            self.assertIsNone(replay(data)[-1])

    def test_side_motion_cannot_be_inferred_from_sum(self):
        data = self.probe(0)
        x = data[-1]['channels']['jaw_texture']
        x['sides'] = [x['mm'],0.]
        y = replay(data)[-1]
        self.assertEqual(y['paired'],'would_pull')
        self.assertEqual(y['bilateral'],'unknown')
        x['sides'] = [None,0.]
        x['mm'] = None
        y = replay(data)[-1]
        self.assertIsNone(y['warnings'][0])
        self.assertEqual(y['bilateral'],'unknown')

    def test_stale_and_inconsistent(self):
        seq = self.probe(1)
        for field in ('duplicate','wrong_pair','sum','missing','infinite'):
            s = deepcopy(seq)
            if field=='duplicate':
                s[-1] = deepcopy(s[-2])
            elif field=='wrong_pair':
                s[-1]['pair'][3] = 'a'*64
            elif field=='sum':
                s[-1]['channels']['jaw_texture']['sides'][0] += .005
            elif field=='missing':
                del s[-1]['channels']['wide_outline']
            else:
                s[-1]['channels']['wide_texture']['mm'] = float('inf')
            with self.subTest(field=field),self.assertRaises(ValueError):
                replay(s)

    def test_full_replay(self):
        p = self.p
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'82316dc713f81a2199793b7eede724ac051fd9f2d5e27182fb3e268e8836118d')
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        cfg = read(p/'start.json')
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h)
        for k,h in cfg['observations'].items():
            self.assertEqual(sha(HOME/k/'summary.json'),h)
        report = study.summarize(self.rows)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual([s[k] for k in ('observations','paired','unpaired','unique_material',
                                        'unique_images')],[218,189,29,125,145])
        self.assertEqual([s['alerts'][k]['found'] for k in ('left','right')],[6,5])
        self.assertEqual([s['alerts'][k]['false_alerts'] for k in ('left','right')],[0,0])
        self.assertEqual(s['results']['paired']['wrong_pull'],3)
        self.assertEqual(s['results']['bilateral']['lost'],33)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'] or s['candidates'])
        rows = deepcopy(self.rows)
        rows[0]['decision']['authority'] = True
        with self.assertRaises(Exception):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
