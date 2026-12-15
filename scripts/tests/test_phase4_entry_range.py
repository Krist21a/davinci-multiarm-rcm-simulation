"""Require a measured blade, intact bearing and synchronous range evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_entry_range_replay as replay
from phase4_entry_range_replay import depth,read,sha


def exposure():
    point = [.001,-.001,.132]
    tip = [.004,-.003,.124]
    obs = dict(digest='camera',bound=True,jaw='closed',mode='measured',tip_m=tip,
               chart=dict(axes=np.eye(3).tolist(),tip_m=tip),
               landmark=dict(prefix=0,point_m=point,cross_checked=False,
                             displacement_m=np.subtract(point,tip).tolist()))
    return dict(observation=obs,bound=True,late=False,agreement=False,ms=40.,reader_ms=37.)


class RangeModel(unittest.TestCase):
    def test_only_along_current_optical_ray(self):
        call = exposure()
        kept = deepcopy(call)
        out = depth.reproject(call,124.021)
        self.assertEqual(kept,call)
        a,b = [v['observation'] for v in (call,out)]
        self.assertEqual(a['landmark']['point_m'],b['landmark']['point_m'])
        self.assertEqual(a['tip_m'],b['raw_tip_m'])
        self.assertEqual(a['digest'],b['digest'])
        self.assertAlmostEqual(b['tip_m'][2],.124021)
        np.testing.assert_allclose(np.cross(a['tip_m'],b['tip_m']),0.,atol=1.e-18)
        depth.visible(out)

    def test_no_recovery_from_missing_stale_or_incompatible_observation(self):
        for field,value in [('bound',False),('late',True),('agreement',True),('ms',200.001)]:
            with self.assertRaises(ValueError):
                depth.reproject(dict(exposure(),**{field:value}),124.)
        for field,value in [('tip_m',None),('jaw','open'),('chart',None),('mode','tracking')]:
            call = exposure()
            call['observation'][field] = value
            with self.assertRaises(ValueError):
                depth.reproject(call,124.)
        for z in [123.949,124.05,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                depth.reproject(exposure(),z)
        call = exposure()
        call['observation']['landmark']['prefix'] = 3
        with self.assertRaises(ValueError):
            depth.reproject(call,124.)

    def test_synchronous_identity_precedes_projection(self):
        record = dict(sha256='one',joints=[0.]*6,compatible=False)
        view = dict(issue=None,call=exposure(),ms=40.)
        image = dict(sha256='one',digest='camera',edge=view,blade=view)
        self.assertFalse(depth.estimate(None,image,[0.]*6,None,record)['compatible'])
        for photo,q in [(dict(image,sha256='two'),[0.]*6),(image,[.001]*6)]:
            with self.assertRaises(ValueError):
                depth.estimate(None,photo,q,None,record)
        record.update(compatible=True,estimate=dict(ok=True,state='compatible',angle_deg=.01),
                      optical=dict(ok=True),issue=None,edge_issue=None)
        out = depth.estimate(None,dict(image,digest='different'),[0.]*6,None,record)
        self.assertFalse(out['compatible'])
        self.assertIn('different',out['issue'])
        record['estimate']['state'] = 'unknown'
        self.assertFalse(depth.estimate(None,image,[0.]*6,None,record)['compatible'])

    def test_hold_out_whole_preparation(self):
        values = np.array([[.0]*4,[.01]*4,[.02]*4,[.03]*4])
        model = depth.offsets(values)
        self.assertAlmostEqual(model['offset_mm'],.015)
        np.testing.assert_allclose(np.array(model['held_mm'])[:,0],[-.02,-.01,.01,.02])
        for bad in [values[1:],values.ravel(),values*np.nan,values*4]:
            with self.assertRaises(ValueError):
                depth.offsets(bad)


class FrozenRangeEvidence(unittest.TestCase):
    def setUp(self):
        self.home = replay.HOME
        self.s = read(self.home/'summary.json')
        self.rows = read(self.home/'scores.json')['rows']

    def test_unchanged_fit_and_predictions(self):
        s = self.s
        self.assertEqual(sha(self.home/'summary.json'),'434706f5aa33b0703f71bdf20f4b3285782b369bbceb9e8e8c3fe24a7da23afc')
        self.assertEqual(s['plan'],replay.PIN)
        self.assertEqual(sha(replay.CAL),s['calibration'])
        self.assertEqual(sha(self.home/'lock.json'),s['lock'])
        self.assertEqual(sha(self.home/'start.json'),read(self.home/'lock.json')['start'])
        self.assertEqual(sha(self.home/'scores.json'),s['scores'])
        start = read(self.home/'start.json')
        self.assertEqual(start['protocol'],replay.protocol())
        for path,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for study,home in replay.PARENTS.items():
            self.assertEqual(start['protocol'][study],sha(home/'estimates/summary.json'))
            self.assertEqual(start['optical'][study],sha(home/'optical/lock.json'))
        cal = read(replay.CAL)
        self.assertEqual(cal['source'],sha(replay.REF.HOME/'reach/summary.json'))
        for station in cal['stations'].values():
            for k,v in depth.offsets(station['groups_mm']).items():
                self.assertEqual(station[k],v)
        self.assertTrue(s['retrospective'])
        self.assertFalse(s['online'] or s['qualification'] or s['closure_authority'] or s['new_families'])

    def test_all_poses_and_original_failure_retained(self):
        result = replay.summarize(self.rows)
        self.assertTrue(all(self.s[k]==v for k,v in result.items()))
        self.assertEqual((result['n'],result['normal'],result['held'],result['incorrect']),(41,21,20,0))
        self.assertEqual(sum(r['angle']['state']=='unknown' for r in self.rows),4)
        self.assertEqual(sum(r['angle']['state']=='misaligned' for r in self.rows),16)
        for row in self.rows:
            self.assertEqual(row['compatible'],row['expected'])
            self.assertEqual(row['compatible'],row['original_compatible'])
            if row['expected']:
                self.assertLess(row['shift_mm'],.05)
                self.assertEqual(row['raw']['target_mm'],row['assisted']['target_mm'])
                self.assertLess(row['raw']['tip_mm'],.05)
                self.assertLess(max(row['assisted'][k+'_mm'] for k in ('tip','target','vector')),.05)
                self.assertLess(row['stage']['error_mm'],.05)
                self.assertTrue(row['stage']['ok'] and row['angle']['ok'])
            else:
                self.assertIsNone(row['shift_mm'])
                self.assertFalse(row['stage']['ok'])
        failed = self.rows[5]
        self.assertGreater(failed['raw_stage']['error_mm'],.05)
        self.assertGreater(failed['raw']['vector_mm'],.05)
        self.assertLess(failed['stage']['error_mm'],.021)
        with self.assertRaises(ValueError):
            replay.summarize(self.rows[:-1])
        invalid = deepcopy(self.rows)
        invalid[-2]['compatible'] = True
        self.assertFalse(replay.summarize(invalid)['passed'])


if __name__=='__main__':
    unittest.main()
