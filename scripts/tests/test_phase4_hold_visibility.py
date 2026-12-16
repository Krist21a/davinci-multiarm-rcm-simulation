"""Record the failed baseline assumption, exact camera crop and independent HOLD measurements."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_hold_visibility_v2 as version
import score_phase4_hold_visibility as corrected
from phase4_hold_visibility import read,sha,color,optics


class Visibility(unittest.TestCase):
    def test_contiguous_unchanged_sensor_crop(self):
        rgb = np.arange(960*1280*3,dtype=np.uint8).reshape(960,1280,3)
        z = np.arange(960*1280,dtype=np.float32).reshape(960,1280)/1.e7
        frame = (dict(stamp=3.,sha256='original'),(rgb,z))
        lens = color.Response(color.SETTINGS[0],.30)
        original,record = version.packet(frame,lens,False)
        for a,b in zip(original,(rgb,z)):
            self.assertTrue(a.flags.c_contiguous)
            np.testing.assert_array_equal(a,b[224:736,384:896])
        self.assertEqual(record['digest'],optics.fingerprint(original))
        negative,other = version.packet(frame,lens,True)
        np.testing.assert_array_equal(original[0],negative[0])
        self.assertFalse(negative[1].any())
        self.assertNotEqual(record['digest'],other['digest'])
        with self.assertRaises(ValueError):
            version.packet(frame,color.Response(color.SETTINGS[0],.15),False)

    def test_check_original_reason(self):
        event = dict(measurement=dict(action='in_band',e_out_mm=0.,MAD_out_mm=0.),staging=None)
        previous = dict(action='in_band',accepted=False,error=0.,mad=0.,issue='incomplete optical staging')
        def compare(row):
            corrected.baseline(event,dict(chain=dict(loaded_ready=row)))
        compare(previous)
        for row in [dict(previous,accepted=True),dict(previous,action='missing'),dict(previous,error=.1),
                    dict(previous,issue='support not in band')]:
            with self.assertRaises(ValueError):
                compare(row)

    def test_diagnostics_and_mechanics(self):
        directory = ROOT/'validation/task'/version.ID
        start,lock,audit,report,summary = [read(directory/(k+'.json')) for k in
                                         ('start','lock','score_start','scores','summary')]
        self.assertEqual(sha(directory/'summary.json'),'302cdf3536cab02af8404dabf2a62653c479408d4a91ad245e482a94292cdb68')
        self.assertEqual(sha(directory/'lock.json'),corrected.LOCK)
        self.assertEqual(summary['lock'],audit['lock'])
        self.assertEqual(audit['lock'],corrected.LOCK)
        self.assertEqual(sha(directory/'score_start.json'),summary['amendment'])
        self.assertEqual(sha(directory/'scores.json'),summary['scores'])
        self.assertEqual(sha(directory/'start.json'),lock['start'])
        self.assertEqual(sha(ROOT/audit['script']),audit['source'])
        self.assertEqual(start['failed_start'],sha(version.HOME/'start.json'))
        for name,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(len(lock['files']),4)
        self.assertEqual(start['settings'],color.SETTINGS)
        for key,value in version.summarize(report).items():
            self.assertEqual(summary[key],value)
        self.assertTrue(summary['diagnostic_only'])
        self.assertFalse(summary['registered_control_passed'] or summary['passed'] or summary['authority']
                         or summary['qualification'] or summary['online'] or summary['new_families'])
        self.assertEqual(summary['steps'],640)
        control = [r['rows'][0] for r in report.values()]
        self.assertEqual([r['ready']['action'] for r in control],['missing']*3+['in_band'])
        self.assertEqual([r['ready']['visible'] for r in control],[6,7,6,7])
        self.assertEqual([r['ready']['pairs']['1-14'] for r in control],[2,1,2,3])
        for row in control:
            self.assertEqual(row['ready']['lifted'],row['ready']['visible'])
            self.assertEqual(row['ready']['by_column'][1::2],[0,0])
            self.assertTrue(row['current']['good'] and row['entrance']['good'])
            self.assertLessEqual(abs(row['current']['error']),.12)
            self.assertFalse(row['staging']['ok'])
        self.assertEqual([max(v[k] for v in summary['settings']) for k in
                          ('ready','entrance','current','accurate','read')],[3,4,4,0,6])
        report.pop(next(iter(report)))
        with self.assertRaises(ValueError):
            version.summarize(report)


if __name__=='__main__':
    unittest.main()
