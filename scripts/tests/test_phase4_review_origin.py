"""No fallback to a different camera pose, repeated exposure or late optical vote."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import phase4_review_origin as review
from phase4_review_origin import read,sha,SLOTS


class OriginalReview(unittest.TestCase):
    def setUp(self):
        self.root = review.rig.HOME/review.ID
        self.plan = read(self.root/'start.json')
        self.rows = read(self.root/'scores.json')
        self.grade = read(self.root/'summary.json')

    def test_sources_and_native_pose(self):
        folder = review.BASE/'observer'
        poses = read(folder/'start.json')['plan']['poses']
        self.assertEqual(self.plan['pose'],list(review.host.fsm.REVIEW))
        self.assertEqual(self.plan['pose'],poses[self.plan['index']])
        self.assertEqual(self.plan['original'],sha(folder/'summary.json'))
        self.assertEqual(self.grade['lock'],sha(self.root/'lock.json'))
        self.assertEqual(self.grade['scores'],sha(self.root/'scores.json'))
        self.assertEqual(read(self.root/'lock.json')['start'],sha(self.root/'start.json'))
        for key,pin in self.plan['sources'].items():
            self.assertEqual(sha(ROOT/key),pin,key)

    def test_native_and_fixed_counted_separately(self):
        old = read(review.BASE/'observer/scores.json')[str(review.INDEX)]
        for name in SLOTS:
            before = self.rows[name]['native']
            for k in ('wide','wide_ok','reason','narrow','narrow_ok','prefix'):
                self.assertEqual(before[k],old[name]['entry'][k],k)
        for k,v in review.summarize(self.plan,self.rows).items():
            self.assertEqual(self.grade[k],v)
        self.assertFalse(any(self.grade[k] for k in ('committed','qualification','authority','online','new_families')))

    def test_different_stamp_or_late_pair_cannot_pass(self):
        row = self.rows[SLOTS[0]]['fixed']
        row.update(total_ms=200.001,combined=False)
        self.assertFalse(review.summarize(self.plan,self.rows)['passed'])
        row['stamp'] += .01
        with self.assertRaises(ValueError):
            review.summarize(self.plan,self.rows)
        self.rows.pop(SLOTS[1])
        with self.assertRaises(ValueError):
            review.summarize(self.plan,self.rows)


if __name__=='__main__':
    unittest.main()
