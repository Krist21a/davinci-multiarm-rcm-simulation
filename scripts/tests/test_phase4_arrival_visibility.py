"""Paired optical reports preserve refusals and never upgrade unsupported points."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_arrival_visibility as first
import phase4_arrival_visibility_v2 as second
import phase4_arrival_outer as outer
import phase4_arrival_ray_audit as ray
from phase4_arrival_visibility import read,sha,HOME,ROOT,SLOTS


def archive(module):
    p = HOME/module.ID
    return p,read(p/'scores.json'),read(p/'summary.json')


class OpticalComparisonTests(unittest.TestCase):
    def test_sealed_studies(self):
        for module,pin in ((first,'f315710725cbf5f45341474ea22c90f4b0ede075201ed4cb855eb4578a810647'),
                           (second,'4049ba3f8d017467287809e9925bc9e7271620686fb7eed6a97f02decc40340e'),
                           (outer,'3bb0989663619ad89378fbb6ddcebd683dea0d5335f2c9811bede6e5993238f4'),
                           (ray,'68a8d71bf6cdd177f455a3004ce4b989feecff2c84ad2fe251df2b2a00b9c0ca')):
            folder,rows,summary = archive(module)
            self.assertEqual(sha(folder/'summary.json'),pin)
            for k,v in read(folder/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/k),v)
            expected = first.summarize(rows) if module==second else module.summarize(rows)
            expected['scores'] = sha(folder/'scores.json')
            if module in (second,ray):
                expected['start'] = sha(folder/'start.json')
            else:
                expected['lock'] = sha(folder/'lock.json')
                self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
            if module==second:
                expected.update(parent=second.PARENT,lock=second.PREDICTION)
            self.assertEqual(expected,summary)
            self.assertFalse(summary['authority'] or summary['qualification'] or summary.get('screen'))

    def test_recovery_clock_only_for_primary_pose(self):
        _,a,_ = archive(first)
        _,b,summary = archive(second)
        second.unchanged(b,a)
        for g in first.PINS:
            self.assertEqual(summary['groups'][g]['blade'],6)
            self.assertEqual(summary['groups'][g]['joint'],3)
            bad = deepcopy(b)
            bad[g][SLOTS[0]][1]['blade']['good'] = False
            with self.assertRaises(ValueError):
                second.unchanged(bad,a)
            bad = deepcopy(b)
            bad[g][SLOTS[1]][0]['wide']['consistent'] = False
            with self.assertRaises(ValueError):
                second.unchanged(bad,a)

    def test_unavailable_depth_cannot_fill_a_missing_ray(self):
        observed = np.zeros((4,4,3))
        observed[:,2] = [.01,.01,.12]
        observed[3,0] = [.02,.01,.12]
        proposal = np.zeros((4,2,3))
        proposal[:,0] = [.03,.02,.12]
        item = dict(facts=dict(xyz=observed.tolist()))
        with patch.object(outer.optical.local,'lift',side_effect=[None,np.array([.04,.01,.11])]) as lift:
            recovered,missing = outer.combine((None,None),item,dict(xyz=proposal.tolist()),[5,6,7])
        self.assertEqual(missing,[5,6])
        self.assertEqual(lift.call_count,2)
        new = outer.optical.values(recovered)
        np.testing.assert_array_equal(new[2,0],[.04,.01,.11])
        new[2,0] = 0.
        np.testing.assert_array_equal(new,observed)
        np.testing.assert_array_equal(outer.optical.values(item),observed)

    def test_keep_correspondence_rejections_and_both_scales(self):
        _,rows,s = archive(ray)
        self.assertEqual(s['tests'],240)
        self.assertEqual(s['causes'],dict(complete=216,identity=24))
        self.assertEqual(s['failed_by_point'],{'0/7':24})
        case = next(v for v in rows[SLOTS[0]][0]['cases'] if v['cause']=='identity')
        case['residual'] = .99
        with self.assertRaises(ValueError):
            ray.summarize(rows)
        _,rows,_ = archive(ray)
        rows[SLOTS[1]][0]['cases'].pop()
        with self.assertRaises(ValueError):
            ray.summarize(rows)
        _,rows,_ = archive(outer)
        rows[SLOTS[0]][0]['paths'][0]['verified'] = True
        with self.assertRaises(ValueError):
            outer.summarize(rows)
