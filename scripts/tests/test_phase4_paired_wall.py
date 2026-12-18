"""Retain the difference between permission to remain still and exact traction estimates."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_paired_wall_replay as study
from phase4_paired_wall_replay import read,sha,pair


class PassiveWall(unittest.TestCase):
    def test_only_passive_evidence(self):
        m = dict(usable=True,pair=[1,14],rows=[5,6,7],action='in_band',e_out_mm=.02,MAD_out_mm=.03)
        self.assertTrue(pair.passive(m))
        for delta in [dict(usable=False),dict(rows=[5,6]),dict(pair=[1,22]),dict(MAD_out_mm=.16),
                      dict(action='would_pull',e_out_mm=.13),dict(action='dispersion')]:
            self.assertFalse(pair.passive(dict(m,**delta)))

    def test_unmodified_originals_and_challenges(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'3a87a771bc5643c6fdfc4996b77a04e3688a21f301307b1836a0e541459f8413')
        self.assertEqual(sha(root/'lock.json'),'440d957efd43c38a91f1899eddb1444b6bbdf79b74d655745431ab0e1785544f')
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        self.assertEqual(read(root/'start.json'),study.registration())
        rows = read(root/'scores.json')
        stats = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(stats,lock=sha(root/'lock.json'),
                                                        scores=sha(root/'scores.json')))
        self.assertEqual((stats['views'],stats['prior'],stats['accepted'],stats['modified']),(20,19,20,1))
        self.assertEqual((stats['unsafe'],stats['negatives'],stats['exact_actions']),(0,14,6))
        self.assertTrue(stats['passed'])
        self.assertFalse(stats['qualification'] or stats['authority'] or stats['new_cuts'])
        changed = next(m for s in rows.values() for m in s.values() if m['changed'])
        self.assertFalse(changed['timing']['functional'])
        self.assertFalse(changed['physical']['agrees'])
        self.assertEqual(changed['physical']['action'],'overstretch_veto')
        self.assertTrue(all(a['state']=='stable' and a['deepest_mm']>=2.5 and a['drift_mm']<.15
                            for v in rows.values() for row in v.values() for a in row['arms'].values()))
        for k in study.NEG:
            modified = deepcopy(rows)
            trial = next(m for s in modified.values() for m in s.values() if m['changed'])
            trial['negative'][k] = False
            self.assertFalse(study.summarize(modified)['passed'])
        changed['outer_mm'] = .151
        with self.assertRaises(ValueError):
            study.summarize(rows)
