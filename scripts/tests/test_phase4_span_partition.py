"""Replay the sealed optical substitution table independently of the F drive."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_span_partition as study
from phase4_span_partition import HOME,ROOT,read,sha


class SpanPartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = HOME/study.ID
        cls.rows = read(cls.p/'scores.json')

    def test_marginal_interactions(self):
        # A three-way interaction splits equally. A singleton stays with its own factor.
        values = [int(mask&1)+6.*(mask==7) for mask in range(8)]
        actual = study.marginal(values)
        np.testing.assert_allclose([actual[k] for k in ('bearing','depth','metric')],[3.,2.,2.])
        with self.assertRaises(Exception):
            study.marginal(values[:-1])

    def test_archived_evidence(self):
        cfg = read(self.p/'start.json')
        s = read(self.p/'summary.json')
        self.assertEqual(sha(self.p/'summary.json'),'c83190e7c5b920fc44024577e84e1408b1ebf035152a57656745cb89d1886c71')
        self.assertEqual(s['lock'],sha(self.p/'lock.json'))
        self.assertEqual(s['scores'],sha(self.p/'scores.json'))
        self.assertEqual(read(self.p/'lock.json')['start'],sha(self.p/'start.json'))
        for f,digest in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),digest)
        self.assertEqual(cfg['physical'],sha(study.ARCHIVE.parent/'lock.json'))
        self.assertEqual(cfg['optical'],sha(study.ARCHIVE/'lock.json'))
        self.assertEqual(cfg['audit'],sha(study.ARCHIVE/'summary.json'))
        parent = read(study.ARCHIVE/'scores.json')
        for name,series in self.rows.items():
            for row,shot in zip(series,parent[name]['recovery']['shots'],strict=True):
                self.assertEqual(row['tick'],shot['tick'])
                for k in ('hd','transverse'):
                    self.assertEqual(shot[k],row['item'][k])
                    if shot[k]['usable']:
                        self.assertAlmostEqual(row['material_mm'][k],shot[k+'_physical']['width_deficit_mm'])
        actual = study.summarize(self.rows)
        self.assertEqual(actual,{k:s[k] for k in actual})
        self.assertEqual((s['observations'],s['paired'],s['missing'],s['three_common']),(17,6,11,0))
        self.assertEqual([x['tick'] for x in s['details'] if x['conflict']],[464,483])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for row in s['details']:
            self.assertEqual(row['common'],[5,6])
            self.assertAlmostEqual(sum(row['parts_mm'].values()),row['delta_mm'])
        self.assertGreater(s['details'][0]['parts_mm']['bearing'],.18)
        self.assertGreater(s['details'][1]['parts_mm']['depth'],.05)

    def test_missing_or_changed_evidence(self):
        records = self.rows['probe_0_0']
        self.assertIsNone(study.partition(records[0]['item']))
        self.assertFalse(study.partition(records[-1]['item'])['authority'])
        for error in ('inner','depth','width','axis','row','result','dropped'):
            rows = deepcopy(self.rows)
            row = rows['probe_0_0'][-1]
            x = row['item']
            if error=='inner':
                x['points'][1][0][1][1][0] += .0001
            elif error=='depth':
                x['points'][1][0][1][0][2] = 0.
            elif error=='width':
                x['hd']['cur_mm'][0] += .01
            elif error=='axis':
                x['axis'] = [0.,0.,0.]
            elif error=='row':
                x['hd']['rows'].pop()
            elif error=='result':
                row['result']['authority'] = True
            else:
                rows['probe_0_0'].pop(0)
            with self.subTest(error=error),self.assertRaises(Exception):
                study.summarize(rows)


if __name__=='__main__':
    unittest.main()
