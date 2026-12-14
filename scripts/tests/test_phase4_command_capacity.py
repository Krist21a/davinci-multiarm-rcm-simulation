"""Separate nominal command counts from actual independent mechanical conditions."""
from itertools import combinations,product
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_command_capacity as capacity


class CommandSpace(unittest.TestCase):
    def test_counts_agree_with_historical_schedules(self):
        report = capacity.source(ROOT/'validation/task/phase4_command_capacity_v1/report.json',
                                 '255e7cbbab8b803e2352c9ba85209dd015cafc744283cafb9c5766eccfed5ef8')
        self.assertEqual(capacity.report(),report)
        self.assertEqual(report['same_rule'],dict(total=726,unused=326,shortfall=74))
        self.assertEqual(report['required'],400)
        self.assertEqual(report['mixed']['lower_bound'],560)
        self.assertEqual(report['mixed']['within_class_min_um'],3)
        self.assertIsNone(report['physical_coverage'])
        self.assertFalse(report['registered'] or report['qualification'] or report['online'])
        self.assertNotIn('jobs',report)

    def test_separation_is_per_arm(self):
        # Differences of 3 and 4 on different arms must not be combined as 5.
        self.assertEqual(capacity.distance((170,180,6,12),(173,180,6,8)),4)
        self.assertEqual(capacity.distance((170,180,6,12),(173,180,10,12)),5)
        mixed = capacity.mixed()
        self.assertEqual(len(mixed),8)
        for s,t in mixed:
            self.assertEqual(sorted((abs(s),abs(t))),[6,12])
            for old in (0,6,12):
                for x,y in product((-old,old),repeat=2):
                    self.assertGreaterEqual(max(abs(s-x),abs(t-y)),6)
        for (x,y),(u,v) in combinations(mixed,2):
            self.assertGreaterEqual(max(abs(x-u),abs(y-v)),6)

    def test_no_duplicate_pair_or_implicit_allowance(self):
        tiny = [(x,y) for x in range(6) for y in range(6)]
        low = capacity.capacity(tiny*3,8,40)
        self.assertEqual(low['lower_bound'],32)
        self.assertFalse(low['sufficient'])
        with self.assertRaises(ValueError):
            capacity.capacity(tiny,10,40)
        with self.assertRaises(ValueError):
            capacity.capacity(tiny,8,33)


if __name__=='__main__':
    unittest.main()
