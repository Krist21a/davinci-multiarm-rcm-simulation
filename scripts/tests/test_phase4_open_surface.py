"""Current material-point sensing and strict historical open-shot replay."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_open_surface_recovery as recovery
from phase4_open_surface_recovery import trial, camera, read, sha

sensor = camera.sensor


class OpenSurface(unittest.TestCase):
    def setUp(self):
        self.x,self.y = np.meshgrid(np.linspace(-3.,3.,145),np.linspace(-1.,1.,49))
        self.skin = abs(self.x)>=1.15
        self.curved = self.x*.013+self.y*.018+self.x**2*.011-self.y**2*.024+self.x*self.y*.005

    def test_translation_of_two_flanks_moves_the_obscured_centre(self):
        for h in (-.09,.13):
            measured = np.where(self.skin,self.curved+h,50.)
            offset,quality = sensor.fit(self.x,self.y,self.skin,measured)
            self.assertAlmostEqual(offset,h,places=9)
            self.assertGreaterEqual(min(quality['support']),500)
            self.assertLess(max(quality['scatter_mm']),1.e-10)

    def test_missing_asymmetric_or_sparse_flank_is_unreadable(self):
        for valid in [self.x<0,self.x>0,(self.y<.7)|(self.x<0),self.y>.85]:
            with self.assertRaises(ValueError):
                sensor.fit(self.x,self.y,valid,self.curved)

    def test_disagreement_scatter_and_steep_slope_reject(self):
        for z in [self.curved+np.sign(self.x)*.12,self.curved+self.y*.4,
                  self.curved+np.random.default_rng(35).normal(0,.5,self.x.shape)]:
            with self.assertRaises(ValueError):
                sensor.fit(self.x,self.y,self.skin,z)

    def test_current_geometry_selects_only_an_unambiguous_section(self):
        geometry,_ = camera.calibration()
        for prefix,k in [(0,3),(3,5),(5,7),(7,9)]:
            v = float(sensor.material.design(prefix)@geometry['along'])
            for delta in (.10,.36,.50):
                self.assertEqual(sensor.sections([0.,-v+delta,0.],geometry)[0],k)
        for relative in ([0.,0.,0.],[1.,-v+.1,0.],[0.,-v+.1,np.nan],[0.,-v+.9,0.]):
            with self.assertRaises(ValueError):
                sensor.sections(relative,geometry)
        with self.assertRaises(ValueError):
            sensor.sections([0.,6.1,0.],dict(geometry,along=[-6.,0.,0.]))

    def test_fixed_calibration_forbids_metadata_and_closed_jaws(self):
        geometry,bias = camera.calibration()
        with self.assertRaises(ValueError):
            sensor.observe(None,dict(jaw='open',observed=True),dict(geometry,station=9),bias)
        with self.assertRaises(ValueError):
            sensor.observe(None,dict(jaw='closed',observed=True),geometry,bias)
        with patch.object(camera,'PIN','0'*64), self.assertRaises(ValueError):
            camera.calibration()

    def test_intercept_check_is_separate_from_shared_calibration(self):
        start = read(trial.HOME/'start.json')
        self.assertEqual(start,trial.fit.registration())
        fit = read(camera.FIT)
        self.assertEqual(fit['start'],sha(trial.HOME/'start.json'))
        self.assertEqual(sha(camera.FIT),camera.PIN)
        self.assertTrue(fit['passed'])
        self.assertEqual(list(fit['held_out']),['fit_0','fit_1'])
        for k,values in fit['held_out'].items():
            self.assertEqual(len(values),4)
            self.assertLess(max(max(x.values()) for x in values),.05)
            self.assertEqual(fit['central_support'][k],[0]*4)


class OpenStorage(unittest.TestCase):
    def test_entry_is_decoded_but_never_passed_to_the_open_reader(self):
        delta = trial.pilot.data
        def arrays(i):
            shape = (17,23) if i%2 else (14,18)
            z = np.full(shape,.12+i*.001,'<f4')
            return np.full((*shape,3),i+32,np.uint8),z,z>0
        background = [(arrays(i)[0],arrays(i)[1].view('<u4')) for i in (16,17)]
        enc = delta.Sequence(background,37)
        source = {}
        for i,key in enumerate(delta.SHOTS):
            stream = BytesIO()
            enc.encode(stream,key,*arrays(i))
            data = stream.getvalue()
            source[key] = data,sha256(data).hexdigest()
        fetched = []
        def fetch(key):
            fetched.append(key)
            return source[key]
        dec = delta.Sequence(background,37)
        frames = list(recovery.shutters(dec,fetch))
        self.assertEqual(fetched,trial.pilot.FRAMES)
        self.assertEqual(dec.index,10)
        self.assertEqual([x[0] for x in frames],trial.FRAMES)
        for i,(frame,values,pin) in enumerate(frames,1):
            self.assertEqual(pin,source[frame+'.npz'][1])
            for x,y in zip(values,arrays(i*2),strict=True):
                np.testing.assert_array_equal(x,y)
        data,_ = source['000_work.npz']
        source['000_work.npz'] = data,'0'*64
        with self.assertRaises(ValueError):
            list(recovery.shutters(delta.Sequence(background,37),fetch))

    def test_no_success_at_boundary_or_on_rejected_exposure(self):
        row = dict(observed=True,passed=False,correct=True,ms=1.,
                   errors_mm=dict(tip=.05,diagonal=.02,relative=.02,edge=.02,axial=.01))
        report = trial.summary([row,dict(observed=False,passed=False,ms=1.)],2)
        self.assertFalse(report['passed'])
        self.assertEqual(report['errors']['tip']['within'],0)
        self.assertEqual(report['errors']['edge']['within'],1)
        self.assertEqual(report['seen'],1)
        with self.assertRaises(ValueError):
            trial.summary([row],2)


if __name__=='__main__':
    unittest.main()
