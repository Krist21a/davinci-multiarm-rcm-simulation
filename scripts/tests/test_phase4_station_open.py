"""A usable original pose cannot substitute for a valid stationary open estimate."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_station_open as exp
from run_phase4_station_open import read,sha,gate,grade


class StationOpen(unittest.TestCase):
    def test_gate(self):
        row = dict(profiles=dict(original=dict(valid=False),
                                 station=dict(valid=True,updates_mm=[.25,.19],rms=[.599,.598,.219])))
        exp.require_station(row)
        for bad in (dict(valid=False),dict(updates_mm=[]),dict(updates_mm=[.251]),
                    dict(rms=[.1,.6,.1]),dict(rms=[.2,.1,.22]),dict(rms=[float('nan'),.1,.1])):
            changed = deepcopy(row)
            changed['profiles']['station'].update(bad)
            with self.assertRaises(ValueError):
                exp.require_station(changed)
        row['profiles']['original']['valid'] = True
        with self.assertRaises(ValueError):
            exp.require_station(row)
        with self.assertRaises(ValueError):
            exp.require_station({})

    def test_schedule(self):
        plan = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        previous = read(exp.prior.SPEC)
        for k in ('views','gates','scope','method','slots','camera','review','response'):
            self.assertEqual(plan[k],previous[k])
        self.assertGreaterEqual(plan['seed_base'],previous['seed_base']+4)
        self.assertEqual(plan['profile'],sha(exp.optical.PROFILE))
        self.assertEqual(plan['transfer'],sha(exp.TRANSFER/'summary.json'))
        self.assertTrue(read(exp.TRANSFER/'summary.json')['passed'])
        self.assertEqual(plan['previous'],sha(exp.PRIOR/'audit/summary.json'))
        self.assertFalse(read(exp.PRIOR/'audit/summary.json')['passed'])



    def test_registered_exposures_and_results(self):
        path = exp.HOME/exp.ID
        start,batch,lock,proof,grades,summary = [read(path/k) for k in (
            'audit/start.json','registration.json','lock.json','audit/lock.json',
            'audit/scores.json','audit/summary.json')]
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(start['protocol'],read(exp.SPEC))
        self.assertEqual(batch['binding'],start['protocol'])
        self.assertEqual(start['sources'],batch['acquisition_sources'])
        self.assertEqual(start['registration'],sha(path/'registration.json'))
        self.assertEqual(start['registration'],lock['registration.json'])
        self.assertEqual(start['lock'],sha(path/'lock.json'))
        self.assertEqual(start['lock'],summary['physical'])
        self.assertEqual(proof['start'],sha(path/'audit/start.json'))
        self.assertEqual(summary['lock'],sha(path/'audit/lock.json'))
        self.assertEqual(summary['scores'],sha(path/'audit/scores.json'))
        self.assertEqual(batch['shutter'],lock['combined.lua'])
        self.assertEqual(batch['controllers'],read(exp.PRIOR/'registration.json')['controllers'])
        self.assertEqual(start['protocol']['profile'],exp.optical.PIN)
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in grade.summarize(grades).items():
            self.assertEqual(summary[k],v)
        for n,g in grades.items():
            self.assertFalse(g['closures'] or g['confirmed'] or g['returned'])
            if g['opening'] and g['opening']['passed']:
                row = g['opening']
                self.assertTrue(row['matched'] and row['observed'] and row['accepted'])
                self.assertLessEqual(row['ms'],200.)
                self.assertLessEqual(row['coarse_mm'],.4)
                self.assertLess(row['tip_mm'],.05)
                self.assertEqual(row['jaw'],'open')
            keys = list(g['observations'])
            self.assertEqual(keys,list(gate.PREFIX[:len(keys)]))
            for k in keys:
                self.assertIn(n+'/'+k+'.npz',lock)
            self.assertEqual(bool(g['opening']),n+'/open.npz' in lock)
            if g['opening']:
                self.assertTrue(g['binding']['accepted'] and g['aligned'] and len(keys)==8)
                self.assertEqual(g['support']['steps'],180)
            else:
                self.assertLessEqual(g['support']['steps'],177)
            if not (g['binding'] and g['binding']['accepted']):
                self.assertFalse(g['approached'] or g['opening'])
                self.assertLessEqual(g['support']['steps'],144)
        self.assertFalse(summary['qualification'] or summary['cut_authority'] or summary['advance_authority'])
        missing_open = deepcopy(grades)
        missing_open[exp.SLOTS[0]]['opening'] = None
        self.assertFalse(grade.summarize(missing_open)['stationary_passed'])
        missing = deepcopy(grades)
        missing.pop(exp.SLOTS[-1])
        with self.assertRaises(ValueError):
            grade.summarize(missing)


if __name__=='__main__':
    unittest.main()
