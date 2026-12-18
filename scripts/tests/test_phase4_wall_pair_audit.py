"""Verify the paired comparison on previously unseen exposures, including unavailable slots."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_wall_pair_audit as study
from phase4_wall_pair_audit import read,sha


class PairedWallAudit(unittest.TestCase):
    def test_v9_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'0af5111c7869c46f6485c2bad6d723d2b0194ecd1e6434ed5676e3ebd9f071a3')
        self.assertEqual(sha(root/'lock.json'),'f9f50d68811a293235a2725daa9f7676cc11a5c4ab9119fc8e443d0a394f228b')
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        plan = read(root/'start.json')
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(study.ROOT/name),pin)
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                        scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['pairs'],report['measured']),(4,3,12))
        self.assertEqual((report['gained'],report['lost'],report['invalid']),(0,0,9))
        self.assertLess(report['stats']['wall']['mae_deg'],report['stats']['raw']['mae_deg'])
        bad = deepcopy(rows)
        x = next(v for v in bad.values() if v)
        x['shots'][0]['digest'] = x['shots'][1]['digest']
        with self.assertRaises(ValueError):
            study.summarize(bad)
        with self.assertRaises(ValueError):
            study.summarize({k:r for k,r in rows.items() if r})
