"""A position that was correct at shutter time can age out even when both jaws hold."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_sag_delay as delay
from phase4_sag_delay import read,sha


class TimeEvidence(unittest.TestCase):
    def test_all_ticks_and_same_jaw_positions_required(self):
        track = [dict(time_s=i*.05,phase='ready' if i else 'entry_level_8',closures=0) for i in range(16)]
        tcp = np.zeros((16,2,3,4))
        self.assertEqual(delay.window(track,tcp,0),0.)
        tcp[7,0,2,3] = .000021
        with self.assertRaises(ValueError):
            delay.window(track,tcp,0)
        tcp[:] = 0.
        for k,v in [('phase','open'),('time_s',.01),('closures',1)]:
            case = track.copy()
            case[7] = dict(case[7],**{k:v})
            with self.assertRaises(ValueError):
                delay.window(case,tcp,0)

    def test_peak_error_is_not_the_final_error(self):
        p = np.zeros((16,3))
        p[4,0] = .05
        check = delay.audit(p,np.eye(3),np.zeros(3))
        self.assertFalse(check['passed'])
        self.assertEqual((check['first_violation_tick'],check['final_mm']),(4,0.))
        self.assertFalse(delay.audit(p,np.eye(3),None)['passed'])
        self.assertTrue(delay.audit(p*.98,np.eye(3),np.zeros(3))['passed'])
        with self.assertRaises(ValueError):
            delay.audit(p[:-1],np.eye(3),np.zeros(3))

    def test_sealed_holds_and_unavailable_pose(self):
        folder = delay.HOME
        self.assertEqual(sha(folder/'summary.json'),'c1bb019cd8655cf16eeed0cf7cc6f67ffd5647e464e9162d9a6e8fa8134a0199')
        s = read(folder/'summary.json')
        self.assertEqual(s['timing'],sha(folder/'timing.json'))
        self.assertEqual(s['first'],sha(delay.check.HOME/'summary.json'))
        self.assertEqual(s['second'],sha(delay.transfer.HOME/'estimates/summary.json'))
        self.assertEqual(s['plan'],sha(delay.SPEC))
        self.assertEqual(s['program'],sha(Path(delay.__file__)))
        self.assertTrue(s['retrospective'])
        self.assertFalse(s['passed'] or s['online'] or s['closure_authority'] or s['qualification'])
        rows = read(folder/'timing.json')['rows']
        self.assertEqual([r['slot'] for r in rows],read(delay.SPEC)['slots'])
        for row in rows:
            self.assertEqual(row['steps']-row['start'],16)
            self.assertEqual(row['support_delta_mm'],0.)
            np.testing.assert_allclose(np.linalg.norm(row['local_mm'],axis=1),row['movement_mm'])
            self.assertGreater(row['final_move_mm'],.05)
            self.assertFalse(row['passed'])
        a,b = rows
        self.assertEqual(a['first_violation_tick'],9)
        self.assertLess(max(a['errors_mm'][:9]),.05)
        self.assertGreater(min(a['errors_mm'][9:]),.05)
        self.assertEqual(b['issue'],'missing stage')
        self.assertNotIn('errors_mm',b)


if __name__=='__main__':
    unittest.main()
