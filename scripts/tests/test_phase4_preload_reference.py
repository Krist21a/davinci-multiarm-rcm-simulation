"""Keep reference station eligibility separate from subsequent depth and motion checks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_preload_reference as study
import phase4_preload_window as window
from phase4_preload_reference import read,sha


class ReferenceStations(unittest.TestCase):
    def receipt(self,exp,pin):
        root = exp.HOME/exp.ID
        self.assertEqual(sha(root/'summary.json'),pin)
        self.assertEqual(read(root/'start.json'),exp.plan())
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        scores = read(root/'scores.json')
        s = read(root/'summary.json')
        self.assertEqual(s,dict(exp.summarize(scores),lock=sha(root/'lock.json'),scores=sha(root/'scores.json')))
        self.assertFalse(s['authority'] or s['qualification'])
        return scores,s

    def test_early_loss_of_correspondence(self):
        rows,s = self.receipt(study,'25e3e573824d98836ab3dad6fc2c46ac8e5442c25334609b68f05b34e70d67ab')
        a,b = s['groups'].values()
        self.assertEqual((a['wide_intact'],b['wide_intact'],b['narrow_intact']),(4,1,4))
        self.assertEqual(b['rejected_with_station_failures'],dict(visibility=3,cycle=3))
        self.assertEqual(rows[study.KEYS[5]]['hd']['overlap'],[5,6])
        for key in (study.KEYS[4],study.KEYS[6],study.KEYS[7]):
            row = rows[key]
            self.assertEqual(sum(v['valid'] for v in row['stations']),2)
            self.assertFalse(row['stations'][0]['visible'][0])
            self.assertEqual(row['sampling']['rays'],0)
        bad = deepcopy(rows)
        bad[study.KEYS[4]]['stations'][0]['plane'] = [False,False]
        with self.assertRaisesRegex(ValueError,'fit after earlier refusal'):
            study.summarize(bad)

    def test_one_image_is_one_exposure_across_all_nine_origins(self):
        rows,s = self.receipt(window,'e9d7122e7d3c9bde6beeba404a5b65d466ecfcba7b1eef77be684522064b810c')
        self.assertEqual((s['images'],s['calls']),(24,216))
        self.assertEqual(s['groups']['post_cut']['any'],0)
        latest = s['groups']['phase4_relax_probe_v5']
        self.assertEqual((latest['original'],latest['majority'],latest['any']),(1,1,3))
        bad = deepcopy(rows)
        bad[window.CASES[0]]['accepted'].pop()
        with self.assertRaisesRegex(ValueError,'invalid sensitivity'):
            window.summarize(bad)
        bad = deepcopy(rows)
        bad[window.CASES[0]]['digest'] = rows[window.CASES[1]]['digest']
        with self.assertRaisesRegex(ValueError,'changed cases'):
            window.summarize(bad)
