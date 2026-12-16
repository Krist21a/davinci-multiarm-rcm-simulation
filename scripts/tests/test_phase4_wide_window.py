"""The optical window must preserve the exact frozen READ measurements, including mistakes."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_window_replay as study
from phase4_wide_window_replay import window,sha,read
import verify_phase4_wide_window_camera as build


class CentralWide(unittest.TestCase):
    def test_exact_rays(self):
        window.verify_camera(*window.VIEW)
        for size in ((511,512,window.VIEW[2]),(512,512,70.),(512,512,np.nan)):
            with self.assertRaises(ValueError):
                window.verify_camera(*size)
        for length,offset,full in zip(window.SHAPE,window.ORIGIN,window.FULL,strict=True):
            v = np.arange(length)
            np.testing.assert_array_equal(((length-1)/2-v)/window.FOCAL,
                                          ((full-1)/2-(offset+v))/study.host.K[2])
        rgb = np.arange(960*1280*3,dtype=np.uint8).reshape(960,1280,3)
        z = np.linspace(.001,.299,960*1280,dtype=np.float32).reshape(960,1280)
        cropped = window.crop(rgb,z)
        for original,frame in zip((rgb,z),cropped,strict=True):
            with self.assertRaises(ValueError):
                window.Rays(frame)
            frame.flags.writeable = False
            p = window.Rays(frame)
            self.assertEqual(p.shape,original.shape)
            np.testing.assert_array_equal(p[224:736,384:896],original[224:736,384:896])
            self.assertIs(p[window.REGION],frame)
            for key in (np.s_[223:735,384:896],np.s_[224:736,384:897],np.s_[:,:],np.s_[224:736:2,384:896]):
                with self.assertRaises(ValueError):
                    p[key]
        for setting in study.SETTINGS:
            native = study.OPTICS(rgb,z,setting)
            actual = study.compact(*cropped,setting)
            for a,b in zip(native,actual,strict=True):
                np.testing.assert_array_equal(b,a[window.REGION])
        with self.assertRaises(ValueError):
            study.compact(cropped[0],np.zeros_like(cropped[1]),study.SETTINGS[0])

    def test_byte_transfer(self):
        source = build.source()
        self.assertEqual(source.replace(b'n != 512*512',b'n != 1280*960'),build.previous.source())
        raw = build.script()
        self.assertEqual(raw.replace(f'width=512,height=512,angle={window.ANGLE!r}'.encode(),
                                     b'width=1280,height=960,angle=math.rad(70)'),build.ORIGINAL())
        path = study.HOME/study.ID/'build'
        plan,report = read(path/'start.json'),read(path/'summary.json')
        self.assertEqual(report['start'],sha(path/'start.json'))
        self.assertEqual(sha(path/'summary.json'),
                         '9bb21427ff25c88bdbdc85bec35ba9f24916bf93a5267d962a5b0e6f98ea91c9')
        self.assertEqual(plan['sizes'],[list(s) for s in build.SIZES])
        self.assertEqual(report['cases'],[dict(width=w,height=h,bytes=w*h*7,exact=True,rejected=4)
                                          for w,h in build.SIZES])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)

    def test_entire_replay(self):
        path = study.HOME/study.ID
        plan,lock,report,rows = (read(path/(k+'.json')) for k in ('start','lock','summary','scores'))
        self.assertEqual(sha(path/'summary.json'),build.OPTICAL)
        self.assertEqual(plan['view'],list(window.VIEW))
        self.assertEqual(plan['study'],sha(study.BASE/'summary.json'))
        self.assertEqual(sha(path/'start.json'),lock['start'])
        self.assertEqual(sha(path/'lock.json'),report['lock'])
        self.assertEqual(sha(path/'scores.json'),report['scores'])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['passed'])
        self.assertFalse(report['new_families'] or report['qualification'] or report['authority'])
        self.assertEqual(report['matched'],378)
        self.assertEqual(report['nominal'],31)
        self.assertEqual(report['counts'],dict(UNCUT=88,UNKNOWN=271,BELOW_CERT=19))
        for problem in ('reclassified','interrupted','duplicate','timeout','altered','deleted'):
            raw = deepcopy(rows)
            first = raw[study.GROUPS[0]][study.SLOTS[0]][0]
            if problem=='timeout':
                first['pair']['combined'] = 200.01
            elif problem=='altered':
                first['second']['matched'] = False
            elif problem=='deleted':
                first.pop('second')
            elif problem=='interrupted':
                k,n = study.prior.MISSING
                raw[k][n][0]['second'] = first['second']
            elif problem=='reclassified':
                first['second']['accepted'] = True
            else:
                first['second']['digest'] = first['pair']['digest']
            with self.subTest(problem=problem):
                if problem in ('timeout','altered','deleted'):
                    self.assertFalse(study.summary(raw)['passed'])
                else:
                    with self.assertRaises(ValueError):
                        study.summary(raw)


if __name__=='__main__':
    unittest.main()
