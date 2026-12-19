"""Both rejected and completed mechanical paths, and unmarked independent local displacement."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_bank_stress_v1 as exp
from run_phase4_bank_stress_v1 import HOME,read,sha,SLOTS,live
import phase4_bank_stress_audit as audit
import phase4_bank_strain_audit as strain
import phase4_outward_contact as replay
import phase4_contact_cadence as cadence
import phase4_contact_taper as taper
from phase4_bank_strain_audit import eye


class BankStress(unittest.TestCase):
    def test_fixture_path_and_readback(self):
        start = np.stack([np.eye(3,4)]*2)
        start[1,0,3] = .022
        u = np.array([1.,0.,0.])
        for order in live.ORDERS:
            events = []
            previous = np.zeros(2)
            total = np.zeros(2)
            for n,(i,travel) in enumerate(live.trajectory(order)):
                step = np.abs(travel-previous)
                self.assertEqual(step[1-i],0.)
                self.assertLessEqual(step[i],.00005+1.e-15)
                total += step
                previous = np.array(travel)
                tcp = start.copy()
                tcp[:,:,3] = live.goals(start,u,travel)
                proof = live.feedback(start,u,travel,tcp)
                np.testing.assert_allclose(proof['displacement_mm'],1000.*previous,atol=1.e-10)
                tcp[i,0,3] += .00002
                with self.assertRaises(ValueError):
                    live.feedback(start,u,travel,tcp)
                events.append(dict(index=i,start=354+2*n,target_m=travel))
            self.assertLessEqual(max(total),.0006+1.e-15)
            proof = audit.verify_path(dict(events=events,complete=True),order)
            np.testing.assert_allclose(np.array(proof['steps'])*.00005,total,atol=1.e-15)
            events[0]['target_m'][0] += .00005
            with self.assertRaises(ValueError):
                audit.verify_path(dict(events=events,complete=True),order)
        with self.assertRaises(ValueError):
            list(live.trajectory([0]*14))
        for vector in ([.0003,0.],[.00025,.00025],[float('nan'),0.]):
            with self.assertRaises(ValueError):
                live.goals(start,u,vector)

    def test_unobserved_or_absent_is_not_a_correct_veto(self):
        def item(observed):
            return dict(reference=dict(action='overstretch_veto'),methods={'test':dict(action=observed)})
        score = audit.compare([item(v) for v in ('overstretch_veto','in_band','missing','would_pull')],'test')
        self.assertEqual(score['correct'],1)
        actual = score['states']['overstretch_veto']
        self.assertEqual((actual['n'],actual['false_normal'],actual['missing'],actual['false_pull']),(4,1,1,1))

    def test_model_can_separate_bank_motion_from_a_rigid_shift(self):
        base = dict(jaw=.24,shaft=-.24,left=.24,right=.24,anchor=-.02,mad=.01)
        shift = eye.estimate(base)
        for model in shift['models'].values():
            np.testing.assert_allclose(list(model['change'].values()),0.,atol=1.e-14)
        self.assertEqual(shift['agreement'],'in_band')
        self.assertFalse(shift['authority'])
        a = eye.estimate(dict(base,jaw=0.,shaft=0.,left=0.,right=.3))
        self.assertEqual(a['agreement'],'unresolved')
        self.assertLess(a['models']['split']['change']['left'],0.)
        self.assertEqual(a['models']['split']['change']['right'],0.)
        self.assertEqual(a['models']['continuous']['change']['left'],0.)
        self.assertEqual(a['models']['lip']['action'],'overstretch_veto')
        for value in (.12,-.12):
            self.assertEqual(eye.classify(value),'in_band')

    def test_missing_input_or_privileged_fields(self):
        a = dict(jaw=0.,shaft=.25,left=.01,right=-.19,anchor=.01,mad=.01)
        for field in ('jaw','shaft','right','mad','anchor'):
            b = eye.estimate(dict(a,**{field:None}))
            self.assertEqual(b['agreement'],'unresolved')
        for b in (dict(a,truth=0.),dict(a,tick=100),dict(a,jaw=True),dict(a,shaft=np.nan)):
            with self.assertRaises(ValueError):
                eye.estimate(b)
        self.assertEqual(eye.estimate(dict(a,mad=.2))['agreement'],'unresolved')

    def test_sealed_fixture_and_rejected_contact(self):
        root = HOME/exp.ID
        f = root/'field'
        self.assertEqual(sha(root/'lock.json'),'05838a8f92dd8626368aa9bc93d95d3a840e320e1420faa650af9ef2bf6f302f')
        self.assertEqual(sha(f/'lock.json'),'a5aee3949528f3471e3fabb57def7c6d0bdd49d3167274d97351d3d305780d67')
        self.assertEqual(sha(f/'summary.json'),'f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921')
        rows = read(f/'scores.json')
        summary = read(f/'summary.json')
        self.assertEqual(summary,dict(audit.summarize(rows),physical=sha(root/'lock.json'),
            lock=sha(f/'lock.json'),scores=sha(f/'scores.json'),scorer=sha(Path(audit.prior.__file__)),
            parent=sha(Path(audit.prior.chain.__file__))))
        self.assertFalse(any(summary['stress_pass'].values()))
        self.assertEqual(summary['executed'],0)
        stopped = rows[SLOTS[0]]
        self.assertEqual(stopped['error'],'lost second deep contact')
        trace = stopped['field']['deep_trace']
        self.assertFalse(trace[-1]['tracked'])
        self.assertTrue(trace[-2]['tracked'])
        for corrupted in (trace[:-1],deepcopy(trace)):
            if len(corrupted)==len(trace):
                corrupted[-1]['tracked'] = True
            with self.assertRaises(ValueError):
                audit.check_contacts(corrupted,stopped['error'],stopped['support']['tracked'],
                                     stopped['support']['steps'])

    def test_sealed_optical_models(self):
        q = HOME/strain.ID
        self.assertEqual(sha(q/'start.json'),'4d121a4ba4fe028c42299a296855595c227fbe8af5b69e8ff99b903e2bc33ba0')
        self.assertEqual(sha(q/'lock.json'),'6d2ac901f618b9d7d7cfb99cd27133e72d6b0f1d63851a702ece339783792082')
        self.assertEqual(sha(q/'summary.json'),'c72f6bf520e60d61a89b09f1f8d3170f303df5be04e38b82067da3a2f984ab8b')
        self.assertEqual(strain.plan(),read(q/'start.json'))
        rows = read(q/'scores.json')
        summary = read(q/'summary.json')
        self.assertEqual(summary,dict(strain.summarize(rows),lock=sha(q/'lock.json'),
            scores=sha(q/'scores.json'),challenge=sha(HOME/exp.ID/'field/summary.json')))
        self.assertFalse(summary['authority'] or summary['qualification'] or any(summary['consider'].values()))
        self.assertEqual(summary['development']['n'],48)
        self.assertEqual(rows[exp.ID][SLOTS[0]]['samples'],[])
        rows[exp.ID][SLOTS[1]]['samples'].pop()
        with self.assertRaises(ValueError):
            strain.summarize(rows)

    def test_equal_endpoints_and_direction(self):
        for mode in replay.MODES:
            grid = replay.travel(mode)
            self.assertEqual(grid.shape,(17,2))
            delta = np.diff(grid,axis=0)
            self.assertTrue(delta.min()>=0. and delta.max()<=.05+1.e-15)
            if mode=='stationary':
                expected = [0.,0.]
            elif mode in ('left_first','right_first','together','together_even'):
                expected = [.15,.15]
            else:
                expected = [.15,0.] if mode.startswith('left') else [0.,.15]
            np.testing.assert_array_equal(grid[12:],np.tile(expected,(5,1)))
        np.testing.assert_array_equal(replay.travel('right_first'),replay.travel('left_first')[:,::-1])
        with self.assertRaises(ValueError):
            replay.travel('outside')
        with self.assertRaises(ValueError):
            replay.measure([dict(step=1,alarms=['psm1:weak']),dict(step=2,alarms=[])])

    def test_native_contact_comparison(self):
        q = HOME/replay.ID
        self.assertEqual(sha(q/'lock.json'),'df600e035a062f335c7df58e51a9bf315afe4599f7f2e7e09f78ad6889e775f4')
        self.assertEqual(sha(q/'summary.json'),'f7a96b76c8304f44e1b880925abee87056ef3481a0b4213cc531c603621636e3')
        self.assertEqual(sha(q/'start.json'),read(q/'lock.json')['start'])
        self.assertEqual(read(q/'start.json'),replay.plan())
        rows = read(q/'scores.json')
        summary = replay.summarize(rows)
        self.assertEqual(dict(summary,lock=sha(q/'lock.json'),scores=sha(q/'scores.json')),
                         read(q/'summary.json'))
        self.assertEqual((summary['reproduced'],summary['comparisons']),(96,44))
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_trajectories'])
        proof = rows[SLOTS[0]]['proof']
        self.assertEqual(proof['alarms'],['psm1:weak'])
        self.assertEqual(proof['first_missing']['step'],6)
        proof['first_missing']['step'] -= 1
        with self.assertRaises(ValueError):
            replay.summarize(rows)

    def test_two_step_cadence_and_mirrored_taper(self):
        half = cadence.travel('half')
        np.testing.assert_array_equal(half,cadence.travel('right_half')[:,::-1])
        for mode in cadence.MODES:
            v = cadence.travel(mode)
            self.assertEqual(v.shape,(30,2))
            np.testing.assert_array_equal(v[1:29:2],v[2:29:2])
            self.assertLessEqual(np.abs(np.diff(v,axis=0)).max(),.05+1.e-15)
            if mode!='quarter':
                self.assertEqual(v[12].sum(),.15)
                self.assertEqual(v[16].sum(),.15)
                self.assertEqual(v[-1].sum(),0.)
        for mode in taper.ORDER:
            v = taper.travel(mode)
            np.testing.assert_array_equal(v[11:],half[11:])
            np.testing.assert_array_equal(v[1:29:2],v[2:29:2])
            if mode.endswith('_reverse'):
                u = taper.travel(mode[:-8])
                np.testing.assert_allclose(np.diff(v[:13:2,0]),np.diff(u[:13:2,0])[::-1],atol=1.e-14)
        with self.assertRaises(ValueError):
            cadence.measure([dict(step=1,alarms=[],mm=[0.,0.])],'quarter')

    def test_native_cadence_and_taper_seals(self):
        for study,pin in ((cadence,'91d2eb9aff539d98cfdb729d21a5ce1391448608c9af1319101da9cbe6f69d2c'),
                          (taper,'62645807bd0542946cfb205158367e1d3e9b3f1c78cdb48141046044bb19e1cd')):
            root = HOME/study.ID
            self.assertEqual(sha(root/'summary.json'),pin)
            self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
            self.assertEqual(read(root/'start.json'),study.plan())
            records = read(root/'scores.json')
            report = study.summarize(records)
            self.assertEqual(dict(report,lock=sha(root/'lock.json'),scores=sha(root/'scores.json')),
                             read(root/'summary.json'))
            self.assertFalse(report['qualification'] or report['authority'] or report['new_trajectories'])
            if study is cadence:
                self.assertIsNone(report['profiles']['quarter']['returned'])
                self.assertFalse(report['consider_fixture'])
            else:
                records[SLOTS[0]]['flat']['lost'][0] = []
                with self.assertRaises(ValueError):
                    study.summarize(records)
