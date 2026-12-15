"""Check stationary sampling and preserve the exact original sensor stream."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','tests')]
import run_phase4_sag_settle as live
import phase4_sag_settle as audit
from run_phase4_sag_settle import camera, read, sha
from test_phase4_work_exposure import Sim


class Acquisition(unittest.TestCase):
    def test_registered_hold(self):
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(cfg['previous'],sha(live.prior.HOME/'audit/summary.json'))
        self.assertEqual(cfg['hold_ticks'],[38,144,160])
        self.assertEqual(cfg['approach_ticks']+cfg['latency_ticks'],cfg['follow_ticks'])
        self.assertEqual(cfg['hold_ticks'][-1]+cfg['follow_ticks'],191)
        self.assertEqual(len(live.sweep(0,1000))+len(live.sweep(1000,0)),160)

    def test_noise_and_packets_identical_across_complete_sequence(self):
        for seed in (4149550,4149551):
            left,right = [np.random.default_rng(seed) for _ in range(2)]
            sim = Sim()
            with patch.dict(camera.packet.VIEWS,work=(40,30,36)):
                for i in range(9):
                    clock = live.OverlappedClock(sim)
                    stamp,arrays = clock.acquire(1,left)
                    ts,other = camera.packet.acquire(Sim(),1,'work',right)
                    self.assertEqual((stamp,sim.size,sim.angle,sim.rendered),(ts,[4,3],.5,i+1))
                    for a,b in zip(arrays,other,strict=True):
                        np.testing.assert_array_equal(a,b,strict=True)
                    self.assertEqual(left.bit_generator.state,right.bit_generator.state)

    def test_noise_cannot_be_reused_or_redirected(self):
        with patch.dict(camera.packet.VIEWS,work=(40,30,36)), ThreadPoolExecutor(max_workers=1) as pool:
            draw = live.NoiseDraw(pool,np.random.default_rng(91))
            with self.assertRaises(ValueError):
                draw.standard_normal((40,30),np.float32)
            with self.assertRaises(ValueError):
                draw.standard_normal((30,40),np.float64)
            draw.standard_normal((30,40),np.float32)
            with self.assertRaises(ValueError):
                draw.standard_normal((30,40),np.float32)

    def test_failed_sensor_keeps_lens_and_waits_for_worker(self):
        sim = Sim()
        original = camera.packet.sensor_arrays
        rng = np.random.default_rng(912)
        ref = np.random.default_rng(912)
        ref.standard_normal((30,40),dtype=np.float32)
        with patch.dict(camera.packet.VIEWS,work=(40,30,36)), patch.object(
                sim,'getVisionSensorImg',side_effect=RuntimeError('failed transfer')):
            with self.assertRaisesRegex(RuntimeError,'failed transfer'):
                live.OverlappedClock(sim).acquire(1,rng)
        self.assertEqual((sim.size,sim.angle),([4,3],.5))
        self.assertIs(camera.packet.sensor_arrays,original)
        self.assertEqual(rng.bit_generator.state,ref.bit_generator.state)


class Timing(unittest.TestCase):
    def test_horizons_include_the_whole_interval(self):
        curve = np.zeros(32)
        for ns,lag in [(1,1),(50_000_000,1),(50_000_001,2),(800_000_000,16)]:
            record = audit.horizons(curve,ns,True)
            self.assertEqual(record['lag'],lag)
            self.assertTrue(record['continuous'])
            bad = curve.copy()
            bad[15+lag] = .05
            self.assertFalse(audit.horizons(bad,ns,True)['continuous'])
            self.assertTrue(audit.horizons(bad,ns,True)['paused'])
        for step in (0,8,15):
            spike = curve.copy()
            spike[step] = .05
            record = audit.horizons(spike,1,True)
            self.assertFalse(record['paused'] or record['continuous'])
        self.assertTrue(audit.horizons(curve,800_000_001,True)['overrun'])
        self.assertFalse(audit.horizons(curve,800_000_001,True)['continuous'])
        self.assertFalse(audit.horizons(None,1,False)['paused'])
        self.assertFalse(audit.horizons(curve,1,False)['continuous'])
        for invalid in (True,0,-1,1.5):
            with self.assertRaises(ValueError):
                audit.horizons(curve,invalid,True)
        for invalid in (curve[:-1],-curve-1.,curve+np.nan):
            with self.assertRaises(ValueError):
                audit.horizons(invalid,1,True)

    def test_signed_motion_and_optical_error(self):
        def row(x,y):
            return dict(compatible=True,ok=True,material=dict(local_mm=[0.,0.,x]),
                        error_vector_mm=[0.,0.,y])
        a,b = row(0.,.005),row(-.035,-.011)
        self.assertAlmostEqual(audit.difference(a,b)['change_mm'],.051)
        self.assertFalse(audit.difference(a,b)['stable'])
        self.assertTrue(audit.difference(a,row(-.035,.011))['stable'])
        self.assertFalse(audit.difference(row(0.,0.),row(.05,0.))['stable'])
        self.assertFalse(audit.difference(a,dict(a,ok=False))['stable'])
        self.assertFalse(audit.difference(a,dict(a,compatible=False))['stable'])

    def test_full_support_clock_and_motion(self):
        track = [dict(time_s=i*.05,phase='preload') for i in range(891)]
        tcp = np.zeros((891,2,3,4))
        log = dict(holds=[],stops=[],commands=[])
        for i,level in enumerate((0,1000,0)):
            first = 143+i*271
            log['holds'].append(dict(index=i,begin=first,end=first+190,down_um=level))
            if i:
                for j,um in enumerate(live.sweep(1000-level,level)):
                    k = first-80+j
                    log['commands'].append(dict(step=k,down_um=um,q=dict.fromkeys(live.base.ARMS,[0.]*6)))
                    tcp[k,:,2,3] = -1.e-6*um
                    track[k]['phase'] = 'sweep_'+str(i)
            last = first
            for tick in (38,144,160):
                number = len(log['stops'])
                end = first+tick
                log['stops'].append(dict(step=end-1,tick=tick,key=live.KEYS[number],down_um=level,index=i))
                for k in range(last,end):
                    track[k]['phase'] = 'entry_level_'+str(number)
                last = end
            for k in range(last,first+191):
                track[k]['phase'] = 'follow_'+str(i)
            tcp[first:first+191,:,2,3] = -level*1.e-6
        result = audit.trajectory(log,track,tcp,np.eye(3))
        self.assertEqual(result['hold_steps'],573)
        self.assertLess(result['peak_delta_mm'],1.e-9)
        track[151]['time_s'] += .05
        with self.assertRaises(ValueError):
            audit.trajectory(log,track,tcp,np.eye(3))
        track[151]['time_s'] -= .05
        tcp[500,0,2,3] += .000021
        with self.assertRaises(ValueError):
            audit.trajectory(log,track,tcp,np.eye(3))


class Receipts(unittest.TestCase):
    home = audit.HOME
    folder = home/'audit'

    def test_binding(self):
        plan = read(self.home/'start.json')
        lock = read(self.home/'shadow-lock.json')
        done = read(self.home/'finish.json')
        start = read(self.folder/'start.json')
        report = read(self.folder/'summary.json')
        data = read(self.folder/'scores.json')
        self.assertEqual(sha(self.folder/'summary.json'),'57662ce84c6138cff4a4276b48be1482596c91a9cd9d739c29b38bccaef54fc3')
        self.assertEqual(sha(self.folder/'scores.json'),report['scores'])
        self.assertEqual(sha(self.folder/'start.json'),report['start'])
        self.assertEqual(start['lock'],sha(self.home/'shadow-lock.json'))
        self.assertEqual(start['capture'],lock['capture'])
        self.assertEqual(lock['capture'],sha(self.home/'finish.json'))
        self.assertEqual(lock['start'],done['start'])
        self.assertEqual(done['start'],sha(self.home/'start.json'))
        self.assertEqual(start['analysis'],sha(Path(audit.__file__)))
        self.assertEqual(start['replay'],sha(Path(audit.previous.__file__)))
        self.assertEqual(start['plan'],sha(live.SPEC))
        self.assertEqual(plan['protocol'],read(live.SPEC))
        self.assertEqual(start['previous'],plan['protocol']['previous'])
        for file,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual(list(lock['files']),audit.SLOTS)
        for slot in audit.SLOTS:
            receipt = done['slots'][slot]
            self.assertEqual(receipt['uncut'],receipt['final'])
            self.assertEqual(receipt['preload'],plan['preloads'][slot])
            self.assertEqual(list(lock['files'][slot]),audit.KEYS)
            for record in data[slot]['measurements']:
                self.assertEqual(lock['files'][slot][record['key']],record['shadow'])
        for k,v in audit.summarize(data).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['live_observations'])
        for k in ('new_families','online_control','motion_authority','qualification','proposed_stage_executed'):
            self.assertFalse(report[k],k)

    def test_changed_record_or_missing_clock_is_rejected(self):
        for field in ('stamp','image','cost','delay','missing'):
            group = read(self.folder/'scores.json')
            case = group[audit.SLOTS[0]]
            measures = case['measurements']
            if field=='stamp':
                measures[1]['finished_stamp'] += .05
            elif field=='image':
                measures[2]['image'] = measures[1]['image']
            elif field=='cost':
                measures[3]['host_ns']['total'] -= 1
            elif field=='delay':
                case['rows'][1]['horizons']['lag'] += 1
            else:
                measures.pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.summarize(group)

    def test_latency_and_late_drift_still_fail(self):
        report = read(self.folder/'summary.json')
        data = read(self.folder/'scores.json')
        self.assertFalse(report['settled'] or report['passed'])
        self.assertEqual(report['status'],'FAIL')
        self.assertEqual([report[k] for k in ('spatial','incorrect','matched','stable')],[18,0,18,6])
        self.assertEqual([report[k] for k in ('within_100ms','within_200ms','memory_100ms')],[0,0,18])
        self.assertLess(report['max_change_mm'],.05)
        for tick,a,b in [('38',2,2),('144',6,6),('160',6,5)]:
            group = report['windows'][tick]
            self.assertEqual((group['paused']['held'],group['continuous']['held']),(a,b))
        miss = data['view_5']['rows'][8]
        self.assertEqual(miss['horizons']['lag'],9)
        self.assertLess(max(miss['errors_mm'][:22]),.05)
        self.assertGreaterEqual(miss['errors_mm'][22],.05)
        for slot in live.SLOTS:
            self.assertTrue(all(report['coverage'][slot].values()))
            for change in data[slot]['changes']:
                self.assertTrue(change['stable'])
        data['view_7']['changes'][1]['stable'] = False
        with self.assertRaises(ValueError):
            audit.summarize(data)


if __name__ == '__main__':
    unittest.main()
