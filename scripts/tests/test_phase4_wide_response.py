"""A fixed colour filter must not touch depth or hide the opened-image controls."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_response_replay as study
from phase4_wide_response_replay import response,read,sha


class ColourTest(unittest.TestCase):
    def test_uniform_and_impulse(self):
        a = np.full((960,1280,3),(255,145,0),np.uint8)
        self.assertTrue(np.array_equal(response.integrate(a),response.mapped(a)))
        a.fill(0)
        a[50,70,1] = 240
        a[0,0,2] = 240
        a.flags.writeable = False
        out = response.integrate(a)
        self.assertFalse(out.flags.writeable)
        np.testing.assert_array_equal(out[49:52,69:72,1],[[9,18,9],[18,36,18],[9,18,9]])
        self.assertEqual(out[0,0,2],81)
        self.assertEqual(a[50,70,1],240)
        self.assertEqual(int(out[:,:,0].sum()),0)

    def test_signed_exposures(self):
        home = study.HOME/study.ID
        data = read(home/'scores.json')
        plan = read(home/'start.json')
        report = read(home/'summary.json')
        self.assertEqual(list(data),plan['names'])
        self.assertEqual(report['lock'],sha(home/'lock.json'))
        self.assertEqual(report['scores'],sha(home/'scores.json'))
        self.assertEqual(read(home/'lock.json')['start'],sha(home/'start.json'))
        for key,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/key),pin,key)
        for key,value in study.summary(data).items():
            self.assertEqual(report[key],value)
        self.assertFalse(report['passed'] or report['committed'] or report['authority'])
        for key,row in data.items():
            self.assertEqual(row['intact'],key.startswith(('binding/','origin/')) or key.endswith('/0'))
            row['integrated']['action'] = 'UNCUT' if row['intact'] else 'UNKNOWN'
        self.assertTrue(study.summary(data)['passed'])
        opened = next(row for row in data.values() if not row['intact'])
        opened['integrated']['action'] = 'UNCUT'
        self.assertFalse(study.summary(data)['passed'])
        data.popitem()
        with self.assertRaises(ValueError):
            study.summary(data)


if __name__=='__main__':
    unittest.main()
