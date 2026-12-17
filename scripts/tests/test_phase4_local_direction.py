"""Check multi-view orientation and the original interlocks on frozen networks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_local_direction_replay as study
from phase4_local_direction_replay import local,HOME,ROOT,read,sha


def observations(angles):
    return [dict(u=np.array([1.,0.,0.]),v=np.array([0.,np.cos(a),np.sin(a)]),digest=str(i))
            for i,a in enumerate(np.deg2rad(angles))]


class Direction(unittest.TestCase):
    def test_agreement(self):
        ref = dict(axes=np.eye(3))
        _,metrics = local.estimate(observations([1.7,1.7,2.2,1.8]),ref)
        self.assertLess(metrics['drift_deg'],2.)
        self.assertGreater(max(metrics['raw_deg']),2.)
        for angles in ([2.4,2.6],[0.,0.,0.,3.],[1.],[-1.4,1.4]):
            with self.assertRaises(ValueError):
                local.estimate(observations(angles),ref)
        same = observations([1.])[0]
        with self.assertRaises(ValueError):
            local.estimate([same,same],ref)

    def test_scored_networks(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        self.assertEqual(sha(folder/'lock.json'),'77a84d6516cf116d2ed2999e2ea55a95c31a3f4b05df44d4c287b1048dd24c1f')
        self.assertEqual(sha(folder/'summary.json'),'0cf8dfeb01567e53779403e1ff3ea213b966a5138e0a9fd077a31bdc4e5e1dd6')
        self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        rows = read(folder/'scores.json')
        data = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(data,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertFalse(data['new_cuts'] or data['authority'] or data['qualification'])
        for name,group in rows.items():
            for k,row in group.items():
                if 'error' in row:
                    continue
                bad = deepcopy(rows)
                bad[name][k]['direction']['drift_deg'] = 3.
                with self.assertRaises(ValueError):
                    study.summarize(bad)


if __name__=='__main__':
    unittest.main()
