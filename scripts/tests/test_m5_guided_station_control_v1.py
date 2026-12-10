"""Station-correction guards for the opt-in development alignment."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
from m5_guided_station_control_v1 import corrected_geometry


def fixture():
    g=(np.array([.0005,0.,0.]),np.array([0.,0.,-.001]),np.array([0.,0.,1.]),np.array([1.,0.,0.]),.0005,True)
    w=SimpleNamespace(_has_cut=True,tick=10,
                      _fix={'tick':10,'normal':np.array([0.,1.,0.])},
                      _fix_valid=Mock(return_value=True),awaiting_new_slit=False,
                      jaws_closed=Mock(return_value=True),
                      _last_est={'cut':{'mode':'slit','front_valid':True},
                                 'scissors':{'jaw_axis':g[2]}})
    return g,w


class StationControlTests(unittest.TestCase):
    def test_before_first_bite_returns_native_by_identity(self):
        g,w = fixture()
        w._has_cut = False
        read = Mock()
        self.assertIs(corrected_geometry(w,g,read,.0015),g)
        read.assert_not_called()

    def test_current_frame_correction_zeroes_the_lateral_residual(self):
        g,w = fixture()
        read = Mock(return_value={'valid':True,'correction_m':-.0005})
        fix_before = dict(w._fix)
        out = corrected_geometry(w,g,read,.0015)
        read.assert_called_once_with(g[0],g[2],w._fix['normal'])
        corrected,tip,direction,lateral,cross,axes_ok = out
        self.assertAlmostEqual(corrected[0],0.)
        self.assertAlmostEqual(cross,0.)
        self.assertAlmostEqual(float((corrected-tip)@direction),float((g[0]-g[1])@g[2]))
        np.testing.assert_array_equal(tip,g[1])
        np.testing.assert_array_equal(direction,g[2])
        np.testing.assert_array_equal(lateral,g[3])
        self.assertIs(axes_ok,True)
        self.assertEqual(w._fix,fix_before)

    def test_guards_refuse_without_a_read(self):
        for label,mutate,axes in (
                ('stale_tick',lambda w:w._fix.update(tick=9),True),
                ('jaws_open',lambda w:setattr(w.jaws_closed,'return_value',False),True),
                ('no_slit',lambda w:w._last_est['cut'].update(mode='pre_cut'),True),
                ('front_invalid',lambda w:w._last_est['cut'].update(front_valid=False),True),
                ('axes_false',lambda w:None,False),
                ('awaiting',lambda w:setattr(w,'awaiting_new_slit',True),True),
                ('fix_expired',lambda w:setattr(w._fix_valid,'return_value',False),True)):
            with self.subTest(kind=label):
                g,w = fixture()
                mutate(w)
                native = g if axes else g[:-1]+(False,)
                read = Mock(return_value={'valid':True,'correction_m':-.0005})
                self.assertIsNone(corrected_geometry(w,native,read,.0015))
                read.assert_not_called()

    def test_bilateral_abstention_or_excess_shift_returns_none(self):
        g,w = fixture()
        for result in ({'valid':False},{'valid':True,'correction_m':.0016}):
            with self.subTest(result=result):
                read = Mock(return_value=result)
                self.assertIsNone(corrected_geometry(w,g,read,.0015))


if __name__=='__main__':
    unittest.main()
