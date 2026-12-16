"""Run the actual safety veto against both read paths, with no simulator dependencies."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import run_phase4_role_sync as live
from run_phase4_role_sync import read,sha,review
from test_phase4_guard_work import Fixture


class Compare(unittest.TestCase):
    def test_same_stamp_and_separate_inputs(self):
        f = Fixture()
        control = live.sample(f,f.port.safe,False)
        actual = []
        self.assertTrue(live.gate(f,f.port.safe,actual,control))
        for row,mode in [(control,False),(actual[0],True)]:
            review.validate(row,mode,1.)
        self.assertEqual(control['digest'],actual[0]['digest'])
        self.assertEqual(f.truth.reads['snapshot'],1)
        self.assertIsNone(f.active)
        self.assertIs(f.sim,f)
        with self.assertRaises(ValueError):
            live.gate(f,f.port.safe,actual,control)
        self.assertEqual(f.truth.reads['snapshot'],2)

    def test_stale_node_or_changed_status_fails(self):
        for fault in ('time','node','contact','rcm','drift','broken'):
            f = Fixture()
            control = live.sample(f,f.port.safe,False)
            if fault=='time':
                f.t += .01
            elif fault=='node':
                f.xyz[-1,-1,0] += 1.e-12
            elif fault=='contact':
                f.stats['grasped']['psm1'] = 2
            elif fault=='rcm':
                f.rcm[1]['collision_blocks'] += 1
            elif fault=='drift':
                f.bad_stamp = True
            else:
                f.edges = f.edges[:-3]
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                live.gate(f,f.port.safe,[],control)
            self.assertIsNone(f.active)
            self.assertIs(f.sim,f)
            self.assertNotIn('call',vars(f))

    def test_recover_after_read_failure(self):
        f = Fixture()
        with patch.object(f.port.baseline,'score',side_effect=RuntimeError('read failed')):
            with self.assertRaisesRegex(RuntimeError,'read failed'):
                live.sample(f,f.port.safe,True)
        self.assertIsNone(f.active)
        self.assertIs(f.sim,f)
        self.assertTrue(f.port.safe())

    def test_missing_or_unpaid_checks(self):
        f = Fixture()
        control = live.sample(f,f.port.safe,False)
        actual = live.sample(f,f.port.safe,True)
        event = dict(visits=[actual]*6,work=[actual],ordinary=control)
        stop = dict(stamp=1.,elapsed_ms=6*actual['ns']*1.e-6)
        obs = dict(stamp=1.,parts_ns=[actual['ns']]+[1]*5,ms=(actual['ns']+5)*1.e-6)
        self.assertEqual(review.compare(event,obs,stop,'arrival')['visits'],6)
        for fault in ('visits','digest','stamp','calls','clock','ns'):
            e = deepcopy(event)
            if fault=='visits':
                e['visits'].pop()
            elif fault=='clock':
                e['work'][0]['ns'] += 1
            elif fault=='digest':
                e['ordinary']['digest'] = '0'*64
            elif fault=='stamp':
                e['ordinary']['stamp'] += .01
            elif fault=='calls':
                e['ordinary']['calls'].pop()
            else:
                e['ordinary']['ns'] = 1
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                review.compare(e,obs,stop,'arrival')


class Sealed(unittest.TestCase):
    def setUp(self):
        self.root = live.HOME/live.ID
        self.b = read(self.root/'registration.json')
        self.guard = read(self.root/'observer/guard_summary.json')
        self.data = read(self.root/'observer/guards.json')
        self.a = read(self.root/'observer/summary.json')
        self.motion = read(self.root/'audit/summary.json')
        self.inputs = read(self.root/'audit/scores.json')

    def test_same_physics_only_read_function_appended(self):
        proof = read(live.PROOF/'source_check/proof.json')
        self.assertEqual(self.b['controllers'],live.recovery.reconstruct(proof['prefix']))
        self.assertEqual(self.b['controllers'],proof['controllers'])
        self.assertEqual(self.b['sweep'],read(live.SPEC))
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(self.b['sweep']['borrowed'],sha(live.PRIOR/'observer/summary.json'))
        self.assertEqual(list(self.data),live.SLOTS)
        for name,pin in self.b['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)

    def test_both_independent_seals(self):
        root = self.root
        files = read(root/'lock.json')
        start = read(root/'observer/start.json')
        seal = read(root/'observer/lock.json')
        self.assertEqual(start['sources'],self.b['acquisition_sources'])
        self.assertEqual(start['plan'],self.b['sweep'])
        self.assertEqual(start['registration'],sha(root/'registration.json'))
        self.assertEqual(start['registration'],files['registration.json'])
        self.assertEqual(start['lock'],sha(root/'lock.json'))
        self.assertEqual(self.motion['start'],start['registration'])
        self.assertEqual(self.motion['lock'],start['lock'])
        self.assertEqual(self.motion['scores'],sha(root/'audit/scores.json'))
        self.assertEqual(self.a['motion'],sha(root/'audit/summary.json'))
        self.assertEqual(self.a['scores'],sha(root/'observer/scores.json'))
        self.assertEqual(self.a['lock'],sha(root/'observer/lock.json'))
        self.assertEqual(seal['start'],sha(root/'observer/start.json'))
        self.assertEqual(list(seal['files']),[n+'.json' for n in live.SLOTS])
        self.assertEqual(self.guard['guards'],sha(root/'observer/guards.json'))
        self.assertEqual(self.guard['observation'],sha(root/'observer/summary.json'))
        self.assertFalse(self.guard['authority'] or self.guard['qualification'])

    def test_every_pair_accounted_for(self):
        for name,session in self.data.items():
            shots = self.inputs[name]['observations']
            self.assertEqual(list(session),list(shots))
            for key,row in session.items():
                self.assertEqual(row['elapsed_ms'],shots[key]['ms'])
                self.assertEqual(row['visits'],(6 if key=='arrival' else 4) if key in live.ROLES else 0)
                self.assertAlmostEqual(row['with_reference_ms'],row['elapsed_ms']+row['ordinary']*1.e-6)
                for mode in ('ordinary','packed'):
                    items = row['calls'][mode]
                    self.assertEqual(len(items),len(review.queries(mode=='packed')))
                    self.assertLessEqual(sum(items),row[mode])
                if row['parts'] is not None:
                    self.assertLessEqual(row['packed'],row['parts'][0])
                    self.assertEqual(sum(row['parts'])*1.e-6,row['elapsed_ms'])
        self.assertEqual(self.motion['shots'],self.guard['pairs'])
        for k,v in review.summarize(self.data).items():
            self.assertEqual(self.guard[k],v)
        self.assertEqual(self.guard['passed'],self.a['passed'] and self.guard['comparison_complete'])
        self.data.pop(live.SLOTS[-1])
        with self.assertRaises(ValueError):
            review.summarize(self.data)

    def test_motion_and_optics_rebuilt(self):
        for key,value in live.audit.work.summarize(self.inputs).items():
            self.assertEqual(self.motion[key],value)
        scores = read(self.root/'observer/scores.json')
        baseline = read(live.REPLAY/'physical.json')['times']['narrow']['median_ms']
        current = live.audit.summarize(self.b['sweep'],scores,self.motion,baseline)
        for key,value in current.items():
            self.assertEqual(self.a[key],value)
        self.assertFalse(self.motion['cut_authority'] or self.motion['advance_authority']
                         or self.motion['closures'] or self.a['authority'] or self.a['qualification'])


if __name__=='__main__':
    unittest.main()
