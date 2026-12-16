"""A sweep is diagnostic. No mixing shutters, views, or interrupted histories."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import phase4_hold_stations as testbed
from phase4_hold_stations import rig,read,sha,ROLES,SLOTS,physical,sensor


def history():
    rows = {t:dict(ms=200.,action='in_band',rows=[4,5,6],error=.12,mad=.15,staging=False) for t in ROLES}
    entry = dict(wide_ok=True,narrow_ok=True,wide='UNCUT',reason=None,combined=False,total_ms=215.,
                 wide_time=True,narrow_time=True,passed=True)
    return dict(testbed.series(rows),rows=rows,control_ms=200.,entry=entry)


class PhysicalStations(unittest.TestCase):
    def setUp(self):
        self.cfg = read(rig.SPEC)
        self.poses = self.cfg['poses']
        self.pairs = {str(i):{n:history() for n in SLOTS} for i in range(16)}

    def test_frozen_intersection_and_early_stop(self):
        self.assertEqual(sha(rig.SPEC),rig.PIN)
        self.assertEqual(len(set(map(tuple,self.poses))),16)
        self.assertEqual(self.poses[1:10],read(rig.STATIONS)['poses'])
        self.assertEqual(testbed.summarize(self.poses,self.pairs,True)['eligible'],list(range(16)))
        self.assertFalse(testbed.summarize(self.poses,self.pairs,False)['eligible'])
        for i,runs in self.pairs.items():
            trial = runs[SLOTS[2]]
            if int(i)%2:
                trial['entry'].update(wide_ok=False,passed=False,reason='no_aperture',wide='UNKNOWN')
            else:
                trial['rows']['near']['ms'] = 200.001
                trial.update(testbed.series(trial['rows']))
        result = testbed.summarize(self.poses,self.pairs,True)
        self.assertEqual(result['hold'],list(range(1,16,2)))
        self.assertEqual(result['entry'],list(range(0,16,2)))
        self.assertFalse(result['eligible'] or result['passed'] or result['authority'])
        self.assertEqual(result['stations'][0]['continuing'],[4,4,3,3,3,3,3])
        self.assertEqual(result['stations'][0]['near'],16)
        trial = self.pairs['0'][SLOTS[2]]
        trial['continuing'].append('park')
        with self.assertRaises(ValueError):
            testbed.summarize(self.poses,self.pairs,True)

    def test_short_refused_changed_and_late_control(self):
        runs = self.pairs['0']
        rec = runs[SLOTS[1]]
        rec['control_ms'] = 200.001
        self.assertFalse(testbed.aggregate(runs,self.poses[0])['hold_ok'])
        rec['control_ms'] = 200.
        rec['rows'].pop('park')
        rec.update(testbed.series(rec['rows']))
        self.assertFalse(testbed.aggregate(runs,self.poses[0])['hold_ok'])
        rec['rows'].pop('near')
        with self.assertRaises(ValueError):
            testbed.series(rec['rows'])
        for key,value in (('ms',float('nan')),('rows',[4,5]),('error',-.121),('mad',.1501)):
            rec = runs[SLOTS[1]] = history()
            rec['rows']['adjusted'][key] = value
            with self.assertRaises(ValueError):
                testbed.aggregate(runs,self.poses[0])

    def test_station_order_and_real_camera_return(self):
        home = np.eye(3),np.zeros(3)
        stops = {}
        for tag in ROLES:
            views = []
            for i,pose in enumerate(self.poses):
                view = dict(pose=pose,cam_R=np.eye(3).tolist(),cam_t=[0.,0.,i*.001])
                if tag=='arrival':
                    view['narrow'] = {}
                views.append(view)
            stops[tag] = dict(stations=views,return_R=home[0].tolist(),return_t=home[1].tolist())
        verify = lambda items:physical.stable_poses(items,self.cfg,home,{})['stable']
        self.assertTrue(verify(stops))
        for key in ('return','pose','duplicate'):
            changed = deepcopy(stops)
            if key=='return':
                changed['verify']['return_t'][0] = 1.1e-8
            elif key=='pose':
                changed['confirm']['stations'][7]['cam_t'][1] = .0001
            else:
                for rec in changed.values():
                    rec['stations'][2]['cam_t'] = [0.,0.,0.]
            self.assertFalse(verify(changed))
        stops['arrival']['stations'][0].pop('narrow')
        with self.assertRaises(ValueError):
            verify(stops)

    def test_real_lens_and_stale_packets(self):
        with self.assertRaises(ValueError):
            sensor.validate_camera(dict(cam_R=np.diag([1.,1.,-1.]),cam_t=[0.,0.,0.]))
        with self.assertRaises(ValueError):
            testbed.timely(-1.)
        self.assertTrue(testbed.timely(0.,200.))
        self.assertFalse(testbed.timely(200.0001))
        self.assertFalse(rig.same_pose((np.eye(3),np.zeros(3)),(np.eye(3),np.ones(3))))


class SealedComparison(unittest.TestCase):
    def test_inputs_prediction_seal_and_recomputed_eligibility(self):
        path = rig.HOME/rig.ID
        folder = path/'observer'
        cfg = read(rig.SPEC)
        batch = read(path/'registration.json')
        lock = read(path/'lock.json')
        start,seal,physical_data,scores,report = [read(folder/(k+'.json')) for k in
                                                 ('start','lock','physical','scores','summary')]
        self.assertEqual(cfg,start['plan'])
        self.assertEqual(cfg,batch['sweep'])
        self.assertEqual(sha(path/'registration.json'),lock['registration.json'])
        self.assertEqual(start['registration'],lock['registration.json'])
        self.assertEqual(sha(path/'lock.json'),start['lock'])
        self.assertEqual(sha(folder/'start.json'),seal['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(sha(folder/'physical.json'),report['mechanics'])
        for files in (start['sources'],batch['acquisition_sources']):
            for k,digest in files.items():
                self.assertEqual(sha(ROOT/k),digest,k)
        self.assertEqual(list(seal['files']),[n+'.json' for n in SLOTS])
        self.assertEqual(sha(rig.ORIGINAL/'lock.json'),cfg['prior'])
        self.assertEqual(sha(rig.ATTRIBUTION/'summary.json'),cfg['foreground'])
        self.assertEqual(list(physical_data['records']),SLOTS)
        for n,m in physical_data['records'].items():
            self.assertIn(n+'/result.json',lock)
            self.assertIn(n+'/run.json',lock)
            self.assertEqual(len(batch['closed_commands'][n]),5)
            if m['passed']:
                self.assertEqual(m['support']['steps'],207)
                self.assertTrue(m['intact'] and m['healthy'] and m['anchored'] and m['camera']['stable'])
                self.assertTrue(all(v['exact'] and v['max_abs']==0 for v in m['exact'].values()))
                self.assertTrue(all(m['matching'].values()))
                for tag in ROLES:
                    for i in range(16):
                        self.assertIn(f'{n}/sweep/{i:02}_{tag}_wide.npz',lock)
                        self.assertEqual(f'{n}/sweep/{i:02}_{tag}_narrow.npz' in lock,tag=='arrival')
        for key,val in testbed.summarize(cfg['poses'],scores,physical_data['passed']).items():
            self.assertEqual(report[key],val,key)
        self.assertFalse(report['authority'] or report['online'] or report['qualification'] or report['new_families'])


if __name__=='__main__':
    unittest.main()
