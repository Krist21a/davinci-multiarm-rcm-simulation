"""The compact REVIEW gate is mandatory even when all subsequent motion looks feasible."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_entry_window as exp
from run_phase4_entry_window import HOME,ID,PRIOR,read,sha,check,roi


class WindowRoute(unittest.TestCase):
    def test_after_arrival_is_interlocked(self):
        for n in range(3,9):
            for count in (0,1):
                reader = exp.Reader(None,None)
                reader.sequence,reader.count = n,count
                with self.assertRaises(ValueError):
                    reader.capture(2,.2,'work')
        for bits in ((False,True),(True,False),(False,False)):
            pair = dict(zip(('committed','accepted'),bits))
            trial = SimpleNamespace(data=dict(pair=pair))
            with patch.object(exp.previous,'measured') as movement:
                with self.assertRaises(ValueError):
                    exp.measured(trial,None,None,None,None,'confirm',{},None)
                movement.assert_not_called()

    def test_native_size_is_mandatory(self):
        from math import radians
        lens = dict(width=1728,height=1280,angle=roi.ANGLE,omit=True)
        receipt = dict(sensor=7,serial=2,work=3,stamp=2.,before=exp.lens.WORK,after=exp.lens.WORK,
                       during=lens,seconds=dict.fromkeys(exp.previous.camera.CLOCKS,.01))
        exp.receipt(receipt,7,2.,2)
        for bad in (dict(receipt,work=2),dict(receipt,stamp=2.1),dict(receipt,sensor=8),
                    dict(receipt,during=dict(lens,width=2560,height=1920,angle=radians(20)))):
            with self.assertRaises(ValueError):
                exp.receipt(bad,7,2.,2)
        self.assertEqual(exp.previous.camera.VIEWS['narrow'],(2560,1920,20))

    def test_verified_motion_and_summary(self):
        home = HOME/ID
        log = read(home/'registration.json')
        summary = read(home/'audit/summary.json')
        self.assertEqual(log['binding'],read(exp.SPEC))
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(summary['physical'],sha(home/'lock.json'))
        self.assertEqual(summary['lock'],sha(home/'audit/lock.json'))
        self.assertEqual(summary['scores'],sha(home/'audit/scores.json'))
        self.assertEqual(read(home/'audit/lock.json')['start'],sha(home/'audit/start.json'))
        self.assertEqual(log['shutter'],read(home/'lock.json')['combined.lua'])
        self.assertEqual(log['module'],read(exp.WINDOW/'build/summary.json')['binary'])
        self.assertEqual(log['shutter'],read(exp.WINDOW/'build/summary.json')['script'])
        self.assertEqual(log['acquisition_sources'],read(home/'audit/start.json')['sources'])
        for key,value in log['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/key),value,key)
        scores = read(home/'audit/scores.json')
        before = read(PRIOR/'audit/scores.json')
        for key,value in exp.summarize(scores,before).items():
            self.assertEqual(summary[key],value)
        for g in scores.values():
            if not g['binding'] or not g['binding']['accepted']:
                self.assertFalse(g['approached'] or g['returned'] or g['confirmed'])
                self.assertLessEqual(g['support']['steps'],144)
            self.assertFalse(g['closures'])
        self.assertFalse(summary['cut_authority'] or summary['qualification'])
        altered = deepcopy(scores)
        altered[exp.SLOTS[0]]['binding'] = None
        missing = exp.summarize(altered,before)
        self.assertFalse(missing['binding_passed'] or missing['narrow_improved'] or missing['passed'])


if __name__=='__main__':
    unittest.main()
