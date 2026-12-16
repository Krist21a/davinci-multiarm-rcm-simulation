"""Calibration identity, exclusion, and scope of image-only open tool transfer."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_open_station_replay as replay
from phase4_open_station_replay import read,sha,eye,calibration,TRAIN


class OpenStation(unittest.TestCase):
    def test_fixed_geometry(self):
        model = eye.calibration()
        self.assertFalse(model.flags.writeable)
        self.assertEqual(model.shape,(23,4))
        np.testing.assert_array_equal(model[:,0],calibration.LEVELS)
        self.assertTrue((model[:,1]>model[:,2]).all())
        self.assertEqual(sha(eye.PROFILE),eye.PIN)
        with self.assertRaises(ValueError):
            calibration.fit(np.zeros((119,5)),np.zeros(3))
        with self.assertRaises(ValueError):
            eye.unique([model,model])

    def test_single_calibration(self):
        folder = replay.CAL
        start,summary = read(folder/'start.json'),read(folder/'summary.json')
        self.assertEqual(sha(folder/'summary.json'),replay.PIN)
        self.assertEqual(summary['start'],sha(folder/'start.json'))
        self.assertEqual(summary['profile'],eye.PIN)
        self.assertEqual(start['slot'],TRAIN)
        self.assertEqual(summary['training'],TRAIN)
        self.assertEqual(summary['stamp_sha256'],read(replay.previous.PRIOR/'lock.json')[TRAIN[5:]+'/open.npz'])
        self.assertEqual(start['levels_mm'],calibration.LEVELS.tolist())
        self.assertFalse(summary['authority'] or summary['qualification'])

    def test_exclusion_and_transfer(self):
        folder = replay.CAL.parent/'transfer'
        report,lock,rows,plan = [read(folder/(n+'.json')) for n in ('summary','lock','scores','start')]
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertNotIn(TRAIN,plan['slots'])
        self.assertEqual(plan['excluded'],read(replay.CAL/'summary.json')['stamp_sha256'])
        self.assertEqual([(r['slot'],r['key']) for r in rows],
                         [(n,k) for n,keys in plan['slots'].items() for k in keys])
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in replay.summary(rows).items():
            self.assertEqual(report[k],v)
        for r in rows:
            if r['jaw']=='open' and r['observed']:
                selected = [name for name,fit in r['profiles'].items() if fit['valid']]
                self.assertEqual(selected,[r['mode']])
                fit = r['profiles'][r['mode']]
                self.assertLessEqual(max(fit['updates_mm']),.25)
                self.assertLess(max(fit['rms'][:2]),.60)
                self.assertLess(fit['rms'][2],.22)
        self.assertFalse(report['qualification'] or report['authority'])
        altered = deepcopy(rows)
        altered[-1]['slot'] = TRAIN
        with self.assertRaises(ValueError):
            replay.summary(altered)
        with self.assertRaises(ValueError):
            replay.summary(rows[:-1])


if __name__=='__main__':
    unittest.main()
