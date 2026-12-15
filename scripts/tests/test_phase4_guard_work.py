"""A real mechanical guard over exact synthetic readbacks. No simulator or qualification labels."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis')]
import run_phase4_guard_work as live
import phase4_guard_work as audit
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


class GuardComparison(unittest.TestCase):
    def sample(self):
        data = read(audit.BASELINE/'scores.json')
        for slot in audit.SLOTS:
            group = data[slot]
            group['steps_packed'] = 763
            group['records'] = dict.fromkeys(audit.RECORDS,True)
            for m in group['measurements']:
                item = dict(stamp=m['stamp'],digest='a'*64)
                m['guard'] = dict(ordinary=dict(item,ns=300),packed=dict(item,ns=200))
        return data

    def test_monitoring_is_independent_of_latency_gate(self):
        data = self.sample()
        result = audit.summarize(data)
        self.assertTrue(result['comparison']['passed'])
        self.assertFalse(result['passed'])
        for i,measurement in enumerate(data['view_5']['measurements'][:4]):
            measurement['guard']['ordinary']['ns'] = 200
            self.assertEqual(audit.summarize(data)['comparison']['passed'],i<3)

    def test_record_difference_defeats_speed(self):
        data = self.sample()
        for k in audit.RECORDS:
            data['view_7']['records'][k] = False
            with self.subTest(key=k):
                self.assertFalse(audit.summarize(data)['comparison']['passed'])
            data['view_7']['records'][k] = True

    def test_missing_step_malformed_pair_and_unaccounted_time(self):
        for name in ('stamp','ns','digest','outside','steps'):
            data = self.sample()
            group = data['view_5']
            row = group['measurements'][1]
            pair = row['guard']
            if name == 'steps':
                group['steps_packed'] -= 1
            elif name == 'outside':
                pair['packed']['ns'] = row['host_ns']['initial']+1
            else:
                pair['ordinary'][name] = dict(stamp=-1,ns=0,digest='f'*64)[name]
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.summarize(data)


class Receipts(unittest.TestCase):
    home = live.HOME
    folder = home/'verified'

    def test_binding(self):
        plan = read(self.home/'start.json')
        lock = read(self.home/'shadow-lock.json')
        done = read(self.home/'finish.json')
        start = read(self.folder/'start.json')
        report = read(self.folder/'summary.json')
        data = read(self.folder/'scores.json')
        self.assertEqual(sha(self.folder/'summary.json'),'98273af837f56db3916adda7ab8f6718399e74d78d83e7564170024ff1e54e5d')
        self.assertEqual(sha(self.folder/'scores.json'),report['scores'])
        self.assertEqual(sha(self.folder/'start.json'),report['start'])
        self.assertEqual(start['lock'],sha(self.home/'shadow-lock.json'))
        self.assertEqual(start['capture'],lock['capture'])
        self.assertEqual(lock['capture'],sha(self.home/'finish.json'))
        self.assertEqual(lock['start'],done['start'])
        self.assertEqual(done['start'],sha(self.home/'start.json'))
        self.assertEqual(start['snapshot'],sha(live.SNAPSHOT))
        self.assertEqual(start['pairing'],sha(Path(audit.paired.__file__)))
        self.assertEqual(start['settling'],sha(Path(audit.reference.__file__)))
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

    def test_fresh_measurements_match_all_safety_inputs(self):
        from statistics import median
        data = read(self.folder/'scores.json')
        report = read(self.folder/'summary.json')
        result = report['comparison']
        self.assertEqual([result[k] for k in ('identical_motion','same_pixels','same_outputs',
                                                'identical_records')],[2,18,18,2])
        self.assertTrue(result['equivalent'])
        pairs = []
        for group in data.values():
            self.assertEqual(group['steps_packed'],763)
            self.assertEqual(group['records'],dict.fromkeys(audit.RECORDS,True))
            for row in group['measurements']:
                a,b = [row['guard'][k] for k in ('ordinary','packed')]
                self.assertEqual(a['digest'],b['digest'])
                self.assertEqual(a['stamp'],b['stamp'])
                self.assertEqual(row['stamp'],b['stamp'])
                self.assertLessEqual(b['ns'],row['host_ns']['initial'])
                pairs.append((a['ns'],b['ns']))
        self.assertEqual(len(pairs),18)
        guard = result['guard']
        self.assertEqual(guard['previous_ms'],median(a for a,b in pairs)/1.e6)
        self.assertEqual(guard['packed_ms'],median(b for a,b in pairs)/1.e6)
        self.assertEqual(guard['faster'],sum(b<a for a,b in pairs))
        self.assertEqual(guard['paired_saving_ms'],median(a-b for a,b in pairs)/1.e6)
        self.assertEqual(result['passed'],guard['faster'] >= 15 and
                         guard['packed_ms'] < guard['previous_ms'])
        self.assertEqual(report['passed'],result['passed'] and report['settled']
                         and report['within_100ms'] == report['memory_100ms'] == 18)

    def test_rebuild_both_scripts_and_bind_interruption(self):
        import phase4_guard_recovery as recovery
        proof = read(self.home/'source_check/proof.json')
        start = read(self.folder/'start.json')
        self.assertEqual(start['proof'],sha(self.home/'source_check/proof.json'))
        self.assertEqual(start['recovery'],sha(Path(recovery.__file__)))
        self.assertEqual(start['controllers'],recovery.verify_proof(proof))
        self.assertNotEqual(start['controllers']['original'],start['controllers']['monitored'])
        prior = read(self.home/'audit/start.json')
        self.assertEqual(start['interrupted'],recovery.INTERRUPTED)
        self.assertEqual(start['interrupted']['start.json'],sha(self.home/'audit/start.json'))
        for k,v in prior.items():
            self.assertEqual(start[k],v,k)
        for field in ('original','monitored','snapshot','native'):
            altered = dict(proof,controllers=dict(proof['controllers'],**{field:'0'*64}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                recovery.verify_proof(altered)
        with self.assertRaises(ValueError):
            recovery.verify_proof(dict(proof,prefix=' '+proof['prefix']))

    def test_late_and_excessive_drift_retained(self):
        summary = read(self.folder/'summary.json')
        self.assertEqual(summary['comparison']['guard']['faster'],18)
        self.assertEqual(summary['comparison']['host']['faster'],16)
        self.assertEqual(summary['spatial'],18)
        self.assertEqual(summary['within_200ms'],0)
        self.assertEqual(summary['windows']['160']['continuous']['held'],5)
        self.assertEqual(summary['status'],'FAIL')
        self.assertFalse(summary['passed'])


if __name__ == '__main__':
    unittest.main()
