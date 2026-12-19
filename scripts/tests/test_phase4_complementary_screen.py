"""Rebuild the frozen optical summaries and exercise fail-closed correspondence checks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn','build')]
import phase4_complementary_screen_v2 as second
from phase4_complementary_screen_v2 import first,HOME,ROOT,sha,read,optical
from phase4_complementary_screen import study,still


class OpticalPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = read(HOME/second.ID/'scores.json')
        cls.pair = next(iter(cls.corpus[still.ID].values()))

    def test_seals(self):
        for module,pin in ((study,first.PIN),(first,second.PIN),
                           (second,'00b665ab0b4678bffd6199fa477663ad0b344411425a9e7b6e83fe69bc45b813')):
            p = HOME/module.ID
            self.assertEqual(sha(p/'summary.json'),pin)
            manifest = read(p/'start.json')
            self.assertEqual(manifest['id'],module.ID)
            self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
            for k,h in manifest['inputs'].items():
                self.assertEqual(sha(ROOT/k),h,k)
            r = module.summarize(read(p/'scores.json'))
            self.assertEqual(read(p/'summary.json'),dict(r,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
            self.assertFalse(r['authority'] or r['qualification'] or r['independent_trials'])

    def test_same_corpus_and_failures(self):
        base = read(HOME/study.ID/'scores.json')
        old = read(HOME/first.ID/'scores.json')
        initial = study.summarize(base)
        self.assertEqual(initial['unique'],dict(n=34,normal=17,abnormal=17,moving=22,stable=12))
        self.assertEqual(len(initial['methods']),6)
        self.assertFalse(any(m['raw']['n'] for m in initial['methods'].values()))
        self.assertFalse(first.summarize(old)['screen'])
        result = second.summarize(self.corpus)
        self.assertTrue(result['screen'])
        self.assertEqual((result['total'],result['unique']),(46,34))
        self.assertEqual(result['methods']['consistent'],
                         dict(n=12,stable=12,moving=0,abnormal=0,wrong_row_width=0))
        self.assertEqual(result['methods']['local']['moving'],16)
        for g,b in self.corpus.items():
            for n,seq in b.items():
                for x,y,z in zip(seq,old[g][n],base[g][n],strict=True):
                    a = x['assessment']
                    self.assertEqual(a['images'],y['assessment']['images'])
                    self.assertEqual(a['images'][5],z['hd'])
                    self.assertEqual([a['images'][i] for i in (4,6)],z['wide'])
                    self.assertEqual((x['still'],x['normal']),(z['stationary'],z['normal']))
                    self.assertEqual(a['consistent'],x['normal'] and x['still'])

    def test_only_mask_population_can_differ(self):
        for seq in self.corpus[still.ID].values():
            for q in seq:
                tracked = q['tracked']
                a,b = tracked['mask_counts']
                self.assertNotEqual(a,b)
                item = tracked['current']
                other = deepcopy(item)
                other['facts']['sheet_pixels'] = b
                self.assertTrue(optical.identical(item,other))
                for k in ('surface_pixels','visible','on_sheet','lifted'):
                    wrong = deepcopy(other)
                    wrong['facts'][k] += 1
                    self.assertFalse(optical.identical(item,wrong))
                wrong = deepcopy(other)
                wrong['facts']['xyz'][2][2][0] += 1.e-9
                self.assertFalse(optical.identical(item,wrong))
                other['facts']['sheet_pixels'] = 0
                self.assertFalse(optical.identical(item,other))

    def test_same_row_and_no_reuse(self):
        x,y = self.pair
        self.assertTrue(optical.consecutive(x,y))
        with self.assertRaises(ValueError):
            optical.consecutive(x,x)
        wrong = deepcopy(y)
        wrong['assessment']['images'][4] = 'other'
        with self.assertRaises(ValueError):
            optical.consecutive(x,wrong)
        wrong = deepcopy(y)
        wrong['assessment']['consistent'] = False
        self.assertFalse(optical.consecutive(x,wrong))
        wrong = deepcopy(y)
        wrong['tracked']['current']['measurement']['rows'] = [4,6,7]
        self.assertFalse(optical.consecutive(x,wrong))

    def test_explain_the_displaced_point(self):
        a,b = [q['tracked']['current'] for q in self.pair]
        self.assertTrue(optical.agree([a,b],[5,6,7]))
        self.assertFalse(optical.incompatible(a,[a,b],[5,6,7]))
        wrong = deepcopy(a)
        wrong['facts']['xyz'][2][0][0] += .005
        self.assertFalse(optical.agree([a,wrong],[5,6,7]))
        self.assertEqual([r['row'] for r in optical.incompatible(wrong,[a,b],[5,6,7])],[6])
        self.assertFalse(optical.incompatible(wrong,[a,wrong],[5,6,7]))
        wrong['facts']['xyz'][2][0][2] = 0.
        self.assertFalse(optical.agree([a,wrong],[5,6,7]))
        self.assertFalse(optical.incompatible(wrong,[a,b],[5,6,7]))


if __name__=='__main__':
    unittest.main()
