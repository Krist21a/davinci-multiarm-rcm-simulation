"""The wide screen tests camera roll on known pilot inputs. It never changes the controller."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
import phase4_wide_roll as screen


def sample():
    y,x = np.mgrid[0:960,0:1280]
    z = ((x+y)%29*.01).astype(np.float32)
    rgb = np.array([x%256,y%256,(x+y)%256]).transpose(1,2,0).astype(np.uint8)
    return dict(K=[1280,960,914.,.30],R=np.eye(3).tolist(),t=[0.,0.,0.]),rgb,z


def reply(action,mm=None):
    item = dict(action=action,reason=None,s_hat_mm=mm,wall_ms=20.,ready_to_reply_ms=23.,observer_wall_ms=18.)
    return dict(committed=action=='UNCUT',reply=item,elapsed_ms=25.,remap_ms=5.)


def controls():
    probes = {i:dict(offset_mm=.36 if i<2 else .50) for i in range(4)}
    seq = {i:[reply('UNCUT'),*(reply('BELOW_CERT',mm) for mm in (3.,5.,7.)),
              reply('TARGET_CERT' if i<2 else 'UNKNOWN',9.)] for i in probes}
    return seq,probes


class FixedRoll(unittest.TestCase):
    def test_all_registered_combinations_and_failures_recorded(self):
        d = ROOT/'validation/task/phase4_wide_roll_v1'
        reg,lock,summary = [screen.load(d/f) for f in ('registration.json','lock.json','summary.json')]
        self.assertEqual(screen.sha(d/'summary.json'),'fc2f59d555b9e3a7232add4c05959bfb6eb18d54976775323955c6211f239082')
        self.assertEqual(screen.sha(d/'lock.json'),summary['lock'])
        self.assertEqual(screen.sha(d/'registration.json'),lock['registration'])
        self.assertEqual(screen.sha(screen.PRIOR),reg['prior'])
        for path,pin in reg['sources'].items():
            self.assertEqual(screen.sha(ROOT/path),pin,path)
        keys = [f'{a}_{m}_{round(1000*f)}.json' for a in screen.ANGLES for m in screen.MODES for f in screen.RANGES]
        self.assertEqual(list(lock['files']),keys)
        self.assertEqual(list(summary['scores']),keys)
        rows = list(summary['scores'].values())
        self.assertEqual(len(rows),124)
        self.assertEqual([max(r[k] for r in rows) for k in ('refs','below','accurate','clean','partial','expired')],
                         [3,3,2,0,0,0])
        self.assertFalse(any(r['passed'] for r in rows) or summary['passed'] or summary['motion_authority'])

    def test_matching_rays_and_camera_basis(self):
        frame = sample()
        for angle in (-30,0,10,30):
            rot,v,u = screen.mapping(angle)
            (meta,color,z),_ = screen.resample(frame,(rot,v,u),.30)
            np.testing.assert_allclose(meta['R'],rot)
            self.assertAlmostEqual(np.linalg.det(rot),1.)
            np.testing.assert_array_equal(color[screen.CROP],frame[1][v,u])
            np.testing.assert_array_equal(z[screen.CROP],frame[2][v,u])
            if angle == 0:
                np.testing.assert_array_equal(z[screen.CROP],frame[2][screen.CROP])
            for y,x in ((0,0),(0,511),(511,511),(134,157)):
                delta = np.array([255.5-x,255.5-y,914.])
                ray = [639.5-u[y,x],479.5-v[y,x],914.]
                self.assertLessEqual(np.max(np.abs(rot@delta-ray)),.5+1.e-10)

    def test_range_only_discards_more_distant_pixels(self):
        frame = sample()
        (meta,color,z),_ = screen.resample(frame,screen.mapping(0),.15)
        orig = frame[2][screen.CROP]
        self.assertEqual(meta['K'][-1],.15)
        np.testing.assert_array_equal(z[screen.CROP],np.where(orig>.15,0.,orig))
        np.testing.assert_array_equal(color[screen.CROP],frame[1][screen.CROP])

    def test_complete_fixed_combination_required(self):
        self.assertTrue(screen.score(*controls())['passed'])
        for i,j,k,val in ((0,0,'committed',False),(0,1,'elapsed_ms',195.1),(2,4,'remap_ms',176.)):
            rows,probes = controls()
            rows[i][j][k] = val
            self.assertFalse(screen.score(rows,probes)['passed'])
        for i,j,k,val in ((2,4,'action','TARGET_CERT'),(1,2,'s_hat_mm',5.81),
                          (1,4,'action','BELOW_CERT'),(2,1,'action','UNKNOWN'),
                          (3,0,'ready_to_reply_ms',float('nan'))):
            rows,probes = controls()
            rows[i][j]['reply'][k] = val
            self.assertFalse(screen.score(rows,probes)['passed'])


if __name__ == '__main__':
    unittest.main()
