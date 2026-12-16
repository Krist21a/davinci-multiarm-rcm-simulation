"""Native unmarked gap measurements must never be treated as completed cuts."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_native_gap_replay as original
import phase4_wide_curve_replay as revised
import phase4_wide_axis_replay as projected
import phase4_wide_scale_replay as fitted
import phase4_wide_transfer_replay as transfer
import phase4_wide_gap_stations as poses
from phase4_native_gap_replay import read,sha,sensor,rig


class WideGeometry(unittest.TestCase):
    def test_single_and_batched_projection_agree(self):
        x,y,z = np.array([501.,703.]),np.array([455.,497.]),np.array([.12,.13])
        batch = sensor.point(x,y,z)
        self.assertEqual(batch.shape,(3,2))
        np.testing.assert_array_equal(batch.T,[sensor.point(*v) for v in zip(x,y,z,strict=True)])
        self.assertEqual(revised.sensor.F,sensor.F)

    def test_gap_requires_two_banks(self):
        def result(x,y,d):
            return sensor.classify(dict(banks=[dict(gap_px=g,lip_px=d) for g in (x,y)]))
        self.assertEqual(result(0.,1.,25.),'CONTINUOUS')
        self.assertEqual(result(4.,5.,16.),'GAP')
        self.assertEqual(result(2.,3.,23.),'UNKNOWN')
        with self.assertRaises(sensor.Unreadable):
            result(4.,.5,16.)

    def test_neither_width_nor_progress_is_a_certificate(self):
        def frame(label,a,b):
            return dict(surface=label,measurement=dict(x=620.,y=501.,z_mm=133.,angle=.5,
                        banks=[dict(length_mm=u) for u in (a,b)]))
        intact = frame('CONTINUOUS',11.,11.)
        gap = frame('GAP',3.4,3.4)
        self.assertTrue(all(8.5<x<9.5 for x in sensor.progress(intact,gap)))
        for x,y in ((gap,gap),(intact,intact),(intact,frame('GAP',3.,3.46)),
                    (intact,frame('UNKNOWN',3.4,3.4)),(frame('CONTINUOUS',10.,10.),gap)):
            with self.assertRaises(sensor.Unreadable):
                sensor.progress(x,y)
        self.assertIs(sensor.progress,revised.sensor.progress)

    def test_invisible_stock_or_inconsistent_depth(self):
        shape = sensor.SHAPE
        rgb = np.zeros((*shape,3),np.uint8)
        z = np.full(shape,.125,np.float32)
        valid = np.ones(shape,bool)
        for module in (sensor,revised.sensor):
            self.assertEqual(module.observe((rgb,z,valid),[{},{}])['surface'],'UNKNOWN')
            with self.assertRaises(ValueError):
                module.transect((rgb,z,~valid))
            with self.assertRaises(ValueError):
                module.observe((rgb,z,valid),[{},dict(slot=1)])


class WideEvidence(unittest.TestCase):
    def archive(self,run):
        folder = ROOT/'validation/task'/run.ID
        plan,lock,report,summary = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['id'],run.ID)
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        self.assertEqual(summary['lock'],sha(folder/'lock.json'))
        self.assertEqual(summary['scores'],sha(folder/'scores.json'))
        self.assertEqual(plan['slots'],rig.NAMES)
        self.assertEqual(plan['keys'],original.KEYS)
        extras = ['calibration.json'] if 'calibration.json' in lock['files'] else []
        self.assertEqual(list(lock['files']),extras+[n+'.json' for n in rig.NAMES])
        self.assertTrue(lock['repeat_refused'] and lock['reset'])
        for name,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),digest,name)
        for k,v in run.summarize(report).items():
            self.assertEqual(summary[k],v,k)
        self.assertEqual(summary['adverse'],40)
        self.assertEqual(summary['cut_called_continuous'],0)
        self.assertFalse(any(summary[k] for k in
                             ('online','new_families','qualification','authority','original_read_accepted')))
        return plan,report,summary

    def test_initial_failures_remain_in_denominators(self):
        plan,rows,stats = self.archive(original)
        self.assertEqual(plan['interruption'],original.ABORTED)
        self.assertEqual([stats[k] for k in ('intact','gap','unknown','measured','accurate')],[7,26,7,4,4])
        self.assertFalse(stats['passed'])
        rows[rig.NAMES[-1]].pop()
        with self.assertRaises(ValueError):
            original.summarize(rows)

    def test_surface_does_not_promote_missing_metrics(self):
        plan,rows,stats = self.archive(revised)
        self.assertEqual(plan['prior_wide'],revised.PIN)
        self.assertEqual(plan['aborted'],revised.ABORTED)
        self.assertEqual((stats['intact'],stats['gap'],stats['unknown'],stats['accurate']),(8,32,0,8))
        self.assertTrue(stats['surface_passed'])
        self.assertFalse(stats['metric_passed'] or stats['passed'])
        for seq in rows.values():
            self.assertEqual(seq[0]['surface'],'CONTINUOUS')
            for r in seq[1:]:
                self.assertEqual(r['surface'],'GAP')
                self.assertTrue(all(b['margin_mm']>2. for b in r['measurement']['banks']))
        rows[rig.NAMES[0]][0]['control'] = False
        self.assertFalse(original.summarize(rows)['surface_passed'])

    def verify_distances(self,run,rows):
        folder = ROOT/'validation/task'/run.ID
        model = read(folder/'calibration.json')
        self.assertEqual(sha(folder/'calibration.json'),read(folder/'lock.json')['files']['calibration.json'])
        axis = model['axis']
        if run is projected:
            self.assertEqual(axis,run.axis.calibration(model['samples']))
        else:
            previous = read(fitted.HOME/'calibration.json')['axis']
            self.assertEqual(axis,run.axis.calibration(model['samples'],previous))
        for seq in rows.values():
            first = None
            for item in seq:
                packet = dict(result=dict(bound=True,surface=item['surface'],measurement=item['measurement']))
                if first is None:
                    first = packet
                    continue
                try:
                    predicted = run.axis.progress(first['result'],packet['result'],axis)
                except sensor.Unreadable:
                    predicted = None
                self.assertEqual(predicted,item['banks_mm'])
                self.assertEqual(predicted,item['projection']['banks_mm'])
        for bad in (dict(axis,x=axis['x']+2.),dict(axis,origin_mm=0.),dict(axis,angle=axis['angle']-.03)):
            with self.assertRaises(sensor.Unreadable):
                run.axis.measurement(first['result'],bad)
        for bad in (dict(first['result'],bound=False),dict(first['result'],surface='UNKNOWN')):
            with self.assertRaises(sensor.Unreadable):
                run.axis.measurement(bad,axis)

    def test_fixed_perspective_limits(self):
        plan,rows,stats = self.archive(projected)
        self.assertEqual(plan['prior'],projected.PIN)
        self.verify_distances(projected,rows)
        self.assertTrue(stats['surface_passed'])
        self.assertEqual((stats['measured'],stats['accurate']),(13,11))
        self.assertFalse(stats['metric_passed'])
        self.assertTrue(any(x is not None and x>8.5 for x in stats['partial_mm']))

    def test_one_scale_shared_between_all_stops(self):
        plan,rows,stats = self.archive(fitted)
        self.assertEqual(plan['previous_axis'],fitted.PIN)
        self.verify_distances(fitted,rows)
        self.assertEqual((stats['measured'],stats['accurate']),(17,15))
        self.assertTrue(stats['surface_passed'])
        self.assertFalse(stats['metric_passed'])
        self.assertEqual(sum(r[0]['projection']['origin'] for r in rows.values()),5)
        self.assertEqual(sum(r[1]['distance_mm'] is not None and not r[1]['accurate']
                             for r in rows.values()),2)
        model = read(ROOT/'validation/task'/fitted.ID/'calibration.json')
        self.assertEqual(model['axis']['counts'],[5,5,4,5])
        model['samples'][0] = [dict(surface='UNKNOWN')]*5
        with self.assertRaises(sensor.Unreadable):
            fitted.axis.calibration(model['samples'],model['axis'])

    def test_failed_cross_calibration_does_not_reach_measurement(self):
        folder = ROOT/'validation/task'/transfer.ID
        self.assertEqual(sha(folder/'start.json'),
                         'b932c9ade51b01af1a4c87497e1f9b64a95c6fba1fcd62b3ad83f9e644bdbcf3')
        self.assertEqual(sha(folder/'calibration_refused.json'),
                         '2d46bf108a259d286cf2dadb9a1629bcb0ca23ceeb65630254a1a219ce236c98')
        start = read(folder/'start.json')
        for name,digest in start['sources'].items():
            self.assertEqual(sha(ROOT/name),digest,name)
        packet = read(folder/'calibration_refused.json')
        prior = read(fitted.HOME/'calibration.json')['axis']
        model = transfer.axis.calibration(packet['samples'],prior)
        self.assertEqual(model,packet['axis'])
        self.assertFalse(packet['authority'] or model['usable'])
        self.assertLess(model['rms_mm'],.45)
        self.assertGreater(model['held_pilot_rms_mm'][1],.45)
        m = packet['samples'][0][0]['wide']['measurement']
        for disabled in (model,dict(model,usable=True)):
            with self.assertRaises(sensor.Unreadable):
                transfer.axis.project(m,disabled)
        self.assertFalse((folder/'scores.json').exists())

    def test_all_station_changes_with_no_retries(self):
        folder = ROOT/'validation/task'/poses.ID
        plan,lock,rows,stats = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(sha(folder/'summary.json'),'4b4d31ed3ea55b3680a18b83e3907d0f4319bbf70e02e5568f98c2f309861ae1')
        for name,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),digest,name)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),stats['lock'])
        self.assertEqual(sha(folder/'scores.json'),stats['scores'])
        self.assertEqual(list(lock['files']),[n+'.json' for n in poses.NAMES])
        ledger = read(poses.STATION)['ledger']
        for n in poses.NAMES:
            seq = [r for r in rows if r['name']==n]
            raw = [v['sha256'] for frame in ledger[n]['views'] for v in frame['views']]
            self.assertEqual([r['shutter'] for r in seq],raw)
            self.assertEqual([r['pose'] for r in seq],list(range(9))*5)
            self.assertTrue(all(r['digest']!=r['adverse']['digest'] for r in seq))
        for key,value in poses.summarize(rows).items():
            self.assertEqual(stats[key],value,key)
        self.assertEqual(stats['perturbations'],dict(initial=31,gaps=96,unknown=33,false_gap=0,
                                                     false_continuous=0,adverse=160))
        self.assertEqual([i for i,p in enumerate(stats['poses']) if p['passed']],[6])
        self.assertFalse(stats['passed'] or stats['authority'])
        rows[10]['digest'] = rows[0]['digest']
        with self.assertRaises(ValueError):
            poses.summarize(rows)


if __name__=='__main__':
    unittest.main()
