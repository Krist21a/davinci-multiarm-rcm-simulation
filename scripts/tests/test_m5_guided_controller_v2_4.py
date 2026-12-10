"""Guard regressions for the v2.4 pre-cut reset and near-trail resume."""
import sys
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
from cut_fsm import S
from m5_guided_controller_v2_2 import GuidedWorldV22
from m5_guided_controller_v2_4 import GuidedFSMV24, GuidedWorldV24
from same_bite_world import SameBiteWorld


def make_world():
    w = object.__new__(GuidedWorldV24)
    w._perc_estimator = SimpleNamespace(_slit_seen=False)
    w._last_est = {'cut':dict(front_valid=True,mode='pre_cut',material_chart={'valid':True})}
    w._fix = dict(front=np.zeros(3),direction=np.array([1.,0,0]),tick=4,epoch=2)
    w._fix_epoch = 2
    w._fix_max_age = 4
    w.tick = 5
    w._anchor_stamp = ('stamp',)
    w._transfer_tick = 5
    w._has_cut = False
    w.vision = True
    w._in_event = False
    w.index = {'psm1':1,'psm2':2,'psm3':3,'ecm':4}
    w.cutter = 'psm2'
    w.awaiting_new_slit = False
    w.event_log = []
    w._fix_valid = MethodType(SameBiteWorld._fix_valid,w)
    return w


class GuidedV24Tests(unittest.TestCase):
    def test_precut_reset_only_for_noncutter_commands(self):
        for name,args,result,resets in (
                ('tissueGrasp',(),True,True),('tissueGrasp',(),False,False),
                ('tissueRelease',(),True,True),('tissueRelease',(),False,True),
                ('setRCMTarget',(1,),True,True),('setRCMTarget',(4,),True,True),
                ('setToolPose',(3,),True,True),
                ('setGrip',(3,),True,True),
                ('setToolPose',(2,),True,False),('setRCMTarget',(2,),True,False),
                ('setGrip',(2,),True,False),('setToolPose',(1,),False,False),
                ('observe',(),True,False)):
            with self.subTest(name=name,result=result):
                w = make_world()
                with patch.object(GuidedWorldV22,'call',return_value=result):
                    w.call(name,*args)
                if resets:
                    self.assertIsNone(w._perc_estimator)
                    self.assertIsNone(w._last_est)
                    self.assertIsNone(w._anchor_stamp)
                    self.assertIsNone(w._transfer_tick)
                    self.assertIsNone(w._fix)
                    self.assertEqual(w._fix_epoch,3)
                    self.assertEqual(w.event_log,[dict(event='guided_v24_precut_reset',
                                                       tick=5,reason=name)])
                else:
                    self.assertIsNotNone(w._perc_estimator)
                    self.assertIsNotNone(w._fix)
                    self.assertFalse(w.event_log)

    def test_seen_slit_blocks_precut_reset(self):
        w = make_world()
        w._perc_estimator._slit_seen = True
        with patch.object(GuidedWorldV22,'call',return_value=True):
            w.call('tissueRelease')
        self.assertIsNotNone(w._perc_estimator)
        self.assertIsNotNone(w._fix)
        self.assertFalse(w.event_log)

    def test_first_closure_latches_and_stops_resets(self):
        w = make_world()
        w._fix = dict(front=np.zeros(3),direction=np.array([1.,0,0]),tick=5,epoch=2)
        with patch.object(GuidedWorldV22,'close_scissors',return_value=True) as close:
            self.assertTrue(w.close_scissors())
        close.assert_called_once()
        self.assertTrue(w._has_cut)
        with patch.object(GuidedWorldV22,'call',return_value=True):
            w.call('tissueRelease')
            w.call('setToolPose',3)
        self.assertIsNotNone(w._perc_estimator)
        self.assertIsNotNone(w._fix)
        self.assertFalse(w.event_log)

    def test_expired_or_borrowed_fix_refuses_closure(self):
        for label,fix,transfer in (('expired',dict(tick=1,epoch=2),None),
                                   ('borrowed',dict(tick=3,epoch=2),5)):
            with self.subTest(kind=label):
                w = make_world()
                w._fix,w._transfer_tick = fix,transfer
                with patch.object(GuidedWorldV22,'close_scissors',return_value=True) as close:
                    self.assertFalse(w.close_scissors())
                close.assert_not_called()
                self.assertFalse(w._has_cut)

    def test_setup_clear_view_does_not_reset_a_seen_slit(self):
        w = make_world()
        w._perc_estimator._slit_seen = True
        w.jaws_closed,w.hold = Mock(return_value=True),Mock()
        f = object.__new__(GuidedFSMV24)
        f.w,f.cfg = w,{'view':{'occlusion_wait_ticks':6}}
        f.cut_started,f.return_to,f.ticks_in_state = False,S.EXPOSE,1
        f.visible,f.go = Mock(return_value=False),Mock()
        obs = SimpleNamespace(scissors_visible=True,tissue_visible=True)
        f.on_clear_view(obs)
        w.hold.assert_called_once()
        f.go.assert_not_called()
        self.assertIsNotNone(w._perc_estimator)
        self.assertIsNotNone(w._fix)
        self.assertFalse(w.event_log)

    def _resume_fixture(self):
        w = SimpleNamespace(trail=['anchor','near','mid','end'],
                            _last_est={'cut':dict(front_valid=True,mode='slit',
                                                  material_chart={'valid':False})},
                            awaiting_new_slit=False,tick=5,
                            _fix=dict(tick=4,epoch=2),_fix_epoch=2,_transfer_tick=5,
                            _fix_max_age=4,resume_index=2,cap=None,advanced_once=True,
                            event_log=[])
        w._fix_valid = MethodType(SameBiteWorld._fix_valid,w)
        f = object.__new__(GuidedFSMV24)
        f.w = w
        f._path = Mock(return_value='fresh')
        f.visible,f.centred,f.go = Mock(return_value=True),Mock(return_value=True),Mock()
        return f,w

    def test_resume_below_returns_to_near_with_verified_fix(self):
        f,w = self._resume_fixture()
        camera = ('R','t')
        f._resume_below('obs',camera,8,.002)
        f._path.assert_called_once_with('obs',['near'],'resume',camera)
        self.assertEqual(w.trail,['anchor','near'])
        self.assertEqual(w.resume_index,1)
        self.assertEqual((w.cap,w.advanced_once),(.002,False))
        self.assertEqual([e['event'] for e in w.event_log],['guided_v2_resume'])
        self.assertEqual(w.event_log[0]['material_source'],'confirmed_same_bite')
        self.assertEqual(f.go.call_args.args,(S.ALIGN,'visual BELOW; closed near-cut return verified','fresh'))

    def test_resume_below_refuses_stale_or_bad_evidence(self):
        for label,mutate in (
                ('stale_transfer',lambda f,w: setattr(w,'_transfer_tick',4)),
                ('awaiting_slit',lambda f,w: setattr(w,'awaiting_new_slit',True)),
                ('memory_front',lambda f,w: w._last_est['cut'].update(mode='pre_cut')),
                ('invalid_front',lambda f,w: w._last_est['cut'].update(front_valid=False)),
                ('off_center',lambda f,w: setattr(f,'centred',Mock(return_value=False))),
                ('not_visible',lambda f,w: setattr(f,'visible',Mock(return_value=False)))):
            with self.subTest(kind=label):
                f,w = self._resume_fixture()
                mutate(f,w)
                with self.assertRaisesRegex(ValueError,'closed resume lacks fresh direct wide'):
                    f._resume_below('obs',('R','t'),8,.002)
                self.assertEqual(w.trail,['anchor','near','mid','end'])
                f.go.assert_not_called()


if __name__=='__main__':
    unittest.main()
