"""A real material deflection cannot be inferred from gripper commands or image count."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_sag_entry as sag
from phase4_sag_entry import trial


class DeflectionChecks(unittest.TestCase):
    def test_normal_drop_relative_to_fixed_rows_survives_a_coordinate_change(self):
        flat = np.zeros((14,24,3))
        flat[:,:,1] = np.arange(14)[:,None]*.001
        flat[0,:,2] = -.0007
        flat[2,11,2],flat[3,12,2] = -.0006,-.0005
        rot = trial.fixture.rotate(np.array([1.,0.,0.]),27.)
        for axes,shift in [(np.eye(3),[0,0,0]),(rot,[.1,.14,-.2])]:
            out = sag.material(flat@axes+shift,axes)
            self.assertAlmostEqual(out['near_mm'],.7)
            self.assertAlmostEqual(out['target_mm'],.55)
            np.testing.assert_allclose(out['local_mm'],[0.,-10.5,-.55],atol=1.e-10)

    def test_coverage_requires_actual_depth_and_excursion(self):
        rows = [dict(key=k,command_um=d,sha256=str(i),material=dict(target_mm=.10),
                     ok=True,compatible=True,blade_ms=57.,angle=dict(ms=38.))
                for i,(k,d) in enumerate(zip(sag.KEYS,trial.plan()['steps_um'],strict=True))]
        self.assertEqual(sag.summarize(rows)['status'],'INSUFFICIENT_SAG')
        rows[4]['material']['target_mm'] = .55
        self.assertTrue(sag.summarize(rows)['passed'])
        rows[0]['material']['target_mm'] = .26
        self.assertFalse(sag.summarize(rows)['coverage'])
        rows[0]['material']['target_mm'] = .1
        rows[4]['ok'] = False
        bad = sag.summarize(rows)
        self.assertEqual((bad['status'],bad['false_compatible']),('FAIL',1))
        rows[4]['compatible'] = False
        self.assertEqual(sag.summarize(rows)['unknown'],1)
        self.assertFalse(sag.summarize(rows)['passed'])
        with self.assertRaises(ValueError):
            sag.summarize(rows[1:])

    def test_actual_gripper_path_on_every_ramp_and_settling_step(self):
        levels = trial.plan()['steps_um']
        stops,commands = [],[]
        tcp = np.zeros((360,2,3,4))
        j = 128
        for i,d in enumerate(levels):
            if i:
                for value in trial.ramp(levels[i-1],d,20):
                    commands.append(dict(step=j,down_um=value,q={a:[0.]*6 for a in sag.ARMS}))
                    tcp[j,:,2,3] = -value*1.e-6
                    j += 1
            tcp[j:j+8,:,2,3] = -d*1.e-6
            j += 8
            stops.append(dict(step=j-1,down_um=d,key=sag.KEYS[i]))
        log = dict(stops=stops,commands=commands)
        positions,stats = sag.trajectory(log,tcp,np.eye(3))
        self.assertEqual((stats['motion_steps'],stats['settling_steps']),(160,72))
        self.assertEqual(positions[4],dict(psm1=1.,psm3=1.))
        for tick in [136,158]:
            broken = tcp.copy()
            broken[tick,1,0,3] += .000021
            with self.assertRaisesRegex(ValueError,'applied displacement'):
                sag.trajectory(log,broken,np.eye(3))
        wrong = deepcopy(log)
        wrong['commands'][8]['step'] += 1
        with self.assertRaisesRegex(ValueError,'changed ramp'):
            sag.trajectory(wrong,tcp,np.eye(3))

    def test_first_arm_is_never_sent_if_partner_ik_fails(self):
        from unittest.mock import MagicMock
        t = MagicMock()
        t.entry = t.port.q.return_value = np.zeros(6)
        t.port.closures = 0
        t.normal = np.array([0.,0.,1.])
        t.target.return_value = np.zeros(3)
        with patch.object(trial.motion,'joint_solution',side_effect=[np.zeros(6),ValueError('blocked')]):
            with self.assertRaisesRegex(ValueError,'blocked'):
                trial.paired_step(t,12.5)
        t.w.tool_command.assert_not_called()
        t.w.steps.assert_not_called()


class RecordedExcursion(unittest.TestCase):
    def setUp(self):
        self.home = trial.HOME
        self.s = sag.read(self.home/'estimates/summary.json')
        self.detail = sag.read(self.home/'estimates/scores.json')

    def test_sealed_physical_and_optical_records(self):
        s = self.s
        self.assertEqual(sag.sha(self.home/'estimates/summary.json'),'e466cd688ae4c0aebdec78eb9f4f3a9da842a786a69719d05f7d59eff36dcb5e')
        self.assertEqual(sag.sha(self.home/'finish.json'),s['capture'])
        start = sag.read(self.home/'start.json')
        done = sag.read(self.home/'finish.json')
        self.assertEqual(done['start'],sag.sha(self.home/'start.json'))
        self.assertEqual(start['protocol'],trial.plan())
        self.assertEqual(start['keys'],sag.KEYS)
        for path,pin in start['sources'].items():
            self.assertEqual(sag.sha(ROOT/path),pin,path)
        slot = done['slots'][sag.SLOT]
        self.assertEqual(slot['uncut'],slot['final'])
        self.assertEqual(slot['preload'],start['preload'])
        for part,key in [('optical','optical'),('estimates','lock')]:
            path = self.home/part
            lock = sag.read(path/'lock.json')
            self.assertEqual(sag.sha(path/'lock.json'),s[key])
            self.assertEqual(sag.sha(path/'start.json'),lock['start'])
            self.assertEqual(list(lock['files']),[sag.SLOT])
        self.assertEqual(sag.read(self.home/'optical/start.json'),dict(
            capture=s['capture'],plan=trial.PIN,code=sag.sha(Path(sag.__file__)),
            anchors=sag.sha(trial.challenge.PARENT/'optical-recovery/start.json'),keys=sag.KEYS,slots=[sag.SLOT]))
        self.assertEqual(sag.read(self.home/'estimates/start.json'),dict(optical=s['optical']))
        self.assertEqual(sag.sha(self.home/'estimates/scores.json'),s['scores'])
        self.assertFalse(s['new_families'] or s['qualification'] or s['online'] or s['closure_authority'])

    def test_support_return_and_material_recovery_are_different(self):
        rows,stats = self.detail['rows'],self.detail['support']
        self.assertEqual((stats['steps'],stats['motion_steps'],stats['settling_steps']),(390,160,72))
        self.assertLessEqual(stats['peak_delta_mm'],.02)
        for arm in sag.ARMS:
            self.assertGreaterEqual(stats[arm]['retained'],3)
            self.assertGreaterEqual(stats[arm]['deepest_mm'],2.5)
            self.assertGreaterEqual(stats[arm]['min_deep_nodes'],2)
            for row in rows:
                self.assertAlmostEqual(row['arms_mm'][arm],.001*row['command_um'],delta=.02)
        sag_mm = [r['material']['target_mm'] for r in rows]
        self.assertEqual(np.argmax(sag_mm),5)
        self.assertEqual(np.argmax([r['command_um'] for r in rows]),4)
        self.assertGreater(sag_mm[-1]-sag_mm[0],.30)
        for row in rows:
            self.assertAlmostEqual(row['material']['local_mm'][2],-row['material']['target_mm'])
        self.assertGreater(np.ptp([r['material']['local_mm'][1] for r in rows]),.08)

    def test_seven_missing_positions_remain_failures_despite_correct_directions(self):
        rows = self.detail['rows']
        result = sag.summarize(rows)
        self.assertTrue(all(self.s[k]==v for k,v in result.items()))
        self.assertEqual(result['large'],sag.KEYS[3:8])
        self.assertEqual((result['status'],result['ok'],result['unknown'],result['false_compatible']),
                         ('FAIL',2,7,0))
        self.assertFalse(result['passed'])
        self.assertEqual([r['blade_issue'] for r in rows],[None]*2+['no measurement']*4+['refused']*3)
        for row in rows:
            self.assertTrue(row['angle']['ok'] and row['angle']['state']=='compatible')
            self.assertLessEqual(max(row['blade_ms'],row['angle']['ms']),200.)
            self.assertEqual(row['compatible'],row['ok'])
            self.assertEqual(row['ok'],row['blade_issue'] is None)
            if row['compatible']:
                self.assertLess(max(row['measurement'][k+'_mm'] for k in ('tip','target','vector')),.05)
                self.assertLess(row['stage']['error_mm'],.05)
            else:
                self.assertFalse(row['measurement']['correct'] or row['stage']['ok'])


if __name__=='__main__':
    unittest.main()
