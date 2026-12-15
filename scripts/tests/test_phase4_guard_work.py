"""A real mechanical guard over exact synthetic readbacks. No simulator or qualification labels."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis')]
import run_phase4_guard_work as live
from run_phase4_guard_work import monitor,read,sha
from seam_damage_v2 import DamageBaseline,KEYS
from seam_topology import SeamTruth


class Source:
    def __init__(self):
        self.sim = self
        self.t = 1.
        self.by = dict(psm1_tcp=1,psm3_tcp=3,j1=8,j2=9)
        self.primary,self.assist,self.cutter = 'psm1','psm3','psm2'
        self.arm_cfg = {'psm2':dict(grip_joints=['j1','j2'])}
        self.cfg = dict(tension=dict(low_strain=.01,high_strain=.19),grasp=dict(min_nodes=3))
        self.index = dict(psm1=1,psm3=3)
        self.truth = SeamTruth(self)
        self.truth.strict = True
        self.sheet_origin = np.zeros(3)
        self.cutline_rest_m = np.ones(14)
        self.edges = np.column_stack([KEYS,np.ones(len(KEYS),int)]).astype('<u2').ravel()
        self.xyz = np.zeros((14,24,3),'<f8')
        self.xyz[:,12,0] = 1.05
        self.stats = dict(exists=True,torn=0,grasped=dict(psm1=4,psm3=7))
        self.rcm = [dict(failures=0,collision_blocks=0,max_drift_m=0.) for _ in range(4)]
        self.port = port = live.base.CUT.base.LivePort.__new__(live.base.CUT.base.LivePort)
        port.w,port.goal,port.closures,port.baseline = self,9,0,DamageBaseline(self.edges)
        self.on_step = None
        self.bad_stamp = False

    def getSimulationTime(self):
        return self.t

    def getJointPosition(self,h):
        return 0.

    def cut_line_tension(self):
        return self.truth.cut_line_tension()

    def steps(self,n):
        for _ in range(n):
            self.t += .05
            self.on_step()

    def call(self,name,*args):
        if name == 'phase4Snapshot':
            side = dict(matrix=list(range(12)),contacts=[])
            return dict(stamp=self.t+int(self.bad_stamp),nodes=self.xyz.tobytes(),edges=self.edges.tobytes(),
                        stats=self.stats,left=side,right=side)
        return {'getRCMStats':self.rcm,'tissueNodes':self.xyz.ravel().tolist(),
                'tissueStats':self.stats,'tissueConstraints':self.edges.tolist()}[name]


class Fixture(monitor.Synchronous,Source):
    pass


class Monitor(unittest.TestCase):
    def test_original_guard_and_full_tables_agree(self):
        f = Fixture()
        verify = monitor.Comparison(f.port)
        self.assertTrue(verify.check_once())
        self.assertIsNone(f.active)
        self.assertIs(f.sim,f)
        row = verify.reference(1.)
        self.assertEqual(row['packed']['digest'],row['ordinary']['digest'])
        self.assertEqual(f.truth.reads['snapshot'],1)
        self.assertEqual(f.truth.reads['cut_line_tension'],2)
        self.assertNotIn('untagged',f.truth.reads_by_purpose)
        with self.assertRaises(ValueError):
            verify.check_once()

    def test_readback_refuses_one_bit_difference(self):
        f = Fixture()
        verify = monitor.Comparison(f.port)
        verify.check_once()
        f.xyz[0,0,0] = np.nextafter(0.,1.)
        with self.assertRaisesRegex(ValueError,'guard mismatch'):
            verify.reference(1.)

    def test_callbacks_use_fresh_data_and_restore_on_failure(self):
        f = Fixture()
        seen = []
        f.monitor_steps = True
        def callback():
            seen.append(f.sim.getSimulationTime())
            with f.truth.purpose('contact_monitor'):
                self.assertEqual(f.truth.nodes()[0,0,0],f.xyz[0,0,0])
        f.on_step = callback
        for i in range(3):
            f.xyz[0,0,0] = float(i)
            f.steps(1)
        self.assertEqual(len(set(seen)),3)
        self.assertEqual(f.snapshots,3)
        f.bad_stamp = True
        with self.assertRaisesRegex(ValueError,'different step'):
            f.steps(1)
        self.assertIs(f.on_step,callback)
        self.assertIs(f.sim,f)
        self.assertIsNone(f.active)
        self.assertEqual(f.snapshots,3)

    def test_unsafe_or_incomplete_never_accepted(self):
        for condition in ['grasp','tear','strain','fault','edges','strict','nodes']:
            f = Fixture()
            if condition == 'grasp':
                f.stats['grasped']['psm1'] = 2
            elif condition == 'tear':
                f.stats['torn'] = 1
            elif condition == 'strain':
                f.xyz[:,12,0] = 1.35
            elif condition == 'fault':
                f.rcm[1]['failures'] = 1
            elif condition == 'edges':
                f.edges = f.edges[:-3]
            elif condition == 'strict':
                f.truth.strict = False
            else:
                f.xyz[3,2,2] = np.nan
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                monitor.Comparison(f.port).check_once()
            self.assertIs(f.sim,f)
            self.assertIsNone(f.active)

    def test_no_command_or_step_inside_monitor(self):
        f = Fixture()
        for callback in [lambda:f.call('setGrip',1,.5), lambda:f.steps(1),
                         lambda:f.synchronous(f.port.safe),lambda:f.call('getBilateralContacts',2)]:
            with self.assertRaises(ValueError):
                f.synchronous(callback)
            self.assertEqual(f.t,1.)
            self.assertIsNone(f.active)
        def advanced():
            f.t += .05
        with self.assertRaisesRegex(ValueError,'advanced'):
            f.synchronous(advanced)

    def test_unchanged_fixture_and_limits(self):
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        for k,v in read(live.native.SPEC).items():
            if k not in ('id','previous','paired_control','method','equivalence'):
                self.assertEqual(cfg[k],v,k)
        self.assertEqual(cfg['previous'],sha(live.REFERENCE/'summary.json'))
        self.assertEqual(cfg['snapshot'],sha(live.SNAPSHOT))


if __name__ == '__main__':
    unittest.main()
