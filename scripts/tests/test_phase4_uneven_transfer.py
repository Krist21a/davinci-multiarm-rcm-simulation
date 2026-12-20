"""Cross-range accuracy is independent of within-pair repeatability."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_transfer as study
from phase4_uneven_transfer import HOME,ROOT,read,sha


class UnevenTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = HOME/study.ID
        cls.data = read(cls.p/'scores.json')

    def test_seals_and_all_readbacks(self):
        p = self.p
        s = read(p/'summary.json')
        cfg = read(p/'start.json')
        self.assertEqual(sha(p/'summary.json'),'20a0026d39355390988a65dff2dee3c8b6d220e7535b7bb62438c5ec0f74379b')
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(study.FORECAST,read(p/'lock.json')['predictions'])
        self.assertEqual(cfg['previous'],study.ORIGINAL)
        self.assertEqual(cfg['sources'],study.PINS)
        for group,h in study.PINS.items():
            self.assertEqual(sha(HOME/group/'summary.json'),h)
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h)
        self.assertEqual(study.grade(deepcopy(self.data)),self.data)
        report = study.summarize(self.data)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual(s['substitutes'],[])
        self.assertEqual(s['groups']['all']['count'],42)
        self.assertEqual(s['groups']['all']['covered'],30)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])

    def test_recompute_each_estimate(self):
        scale = read(HOME/study.NEW/'start.json')['calibration']
        old = read(HOME/study.PREVIOUS/'start.json')['models']
        fresh = read(HOME/study.NEW/'scores.json')
        archive = read(HOME/study.HISTORY/'scores.json')['records']
        lookup = {tuple(x['sample']['pair']):x['sample']['channels'] for x in archive
                  if x['group']==study.trial.ID}
        for q in self.data['rows']:
            self.assertNotIn(q['images'],scale['images'])
            if q['group']=='uneven':
                v = fresh[q['slot']]['observation']['samples'][q['index']]
                self.assertEqual(v['images'],q['images'])
                z = v['channels']
            else:
                z = lookup[tuple(q['images'])]
            self.assertEqual(study.estimate(z,scale['gains'],old),q['sides'])
            for side in q['sides']:
                self.assertEqual(list(side['readings']),list(study.METHODS))
        bad = deepcopy(z)
        bad['wide_texture'].update(sides=[None,None],mm=None)
        with self.assertRaises(Exception):
            study.estimate(bad,scale['gains'],old)

    def test_no_repeated_frame_or_motion_during_repeat(self):
        for key in ('images','actual','tick'):
            data = deepcopy(self.data)
            a,b = data['rows'][:2]
            b[key] = [9.,9.] if key=='actual' else a[key]
            with self.subTest(field=key),self.assertRaises(Exception):
                study.summarize(data)


if __name__=='__main__':
    unittest.main()
