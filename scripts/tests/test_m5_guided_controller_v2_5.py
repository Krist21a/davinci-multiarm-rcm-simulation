"""Guard regressions for the v2.5 stationary permit and masked rollback."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
from cut_fsm import CutTaskFSM, Observation, S
from m5_guided_controller_v2_4 import GuidedFSMV24
from m5_guided_controller_v2_5 import GuidedFSMV25, GuidedWorldV25


class GuidedV25Tests(unittest.TestCase):
    def _fsm(self,w,state=S.ALIGN,ticks=1):
        f = object.__new__(GuidedFSMV25)
        f.w,f.go = w,Mock()
        f.state,f.ticks_in_state = state,ticks
        f.cfg = {'budgets':{'align_ticks':10}}
        return f

    def _obs(self):
        return Observation(False,False,None,{},0.,0,0.,tissue_visible=True)

    def test_stationary_permit_is_single_use(self):
        w = SimpleNamespace(tick=5,_alignment_epoch=2,jaws_closed=Mock(return_value=True),
                            precision_geometry=Mock(side_effect=AssertionError('no precision read')))
        f = self._fsm(w)
        with patch.object(GuidedFSMV24,'on_align',lambda self,obs: setattr(self,'state',S.CUT)):
            f.on_align('obs')
        self.assertEqual(f.align_permit,(6,2))
        w.tick = 6
        with patch.object(CutTaskFSM,'on_cut',return_value='done') as cut:
            self.assertEqual(f.on_cut('obs'),'done')
        cut.assert_called_once()
        w.precision_geometry.assert_not_called()
        f.on_cut('obs')
        self.assertEqual(cut.call_count,1)
        self.assertEqual(f.go.call_args.args[0],S.ALIGN)
        f.align_permit,w._alignment_epoch = (6,2),3
        f.on_cut('obs')
        self.assertEqual(cut.call_count,1)
        self.assertEqual(f.go.call_args.args[0],S.ALIGN)

    def test_supervise_masks_and_rolls_back_a_masked_view_check(self):
        w = SimpleNamespace(tick=5,_alignment_epoch=2,occluder=None,
                            _last_est={'scissors':{'valid':False}},
                            pending_view_check=(5,2,'origin',3,.004),
                            jaws_closed=Mock(return_value=True),
                            rollback_alignment=Mock(return_value=True))
        f = self._fsm(w)
        seen = {}
        def masked(self,o):
            seen.update(scissors_visible=o.scissors_visible,cut_site_visible=o.cut_site_visible,
                        cut_site_offset=o.cut_site_offset)
            return False
        with patch.object(CutTaskFSM,'supervise',masked):
            self.assertTrue(f.supervise(self._obs()))
        self.assertEqual(seen,dict(scissors_visible=True,cut_site_visible=True,cut_site_offset=0.))
        w.rollback_alignment.assert_called_once_with('origin',3,.004)
        self.assertIsNone(w.pending_view_check)
        f.go.assert_not_called()

    def test_supervise_never_rolls_back_outside_the_masked_window(self):
        for label,check,occluder,mech,outcome in (
                ('mechanical',(5,2,'o',3,.004),None,True,True),
                ('occluder',(5,2,'o',3,.004),42,False,False),
                ('epoch',(5,3,'o',3,.004),None,False,False)):
            with self.subTest(kind=label):
                w = SimpleNamespace(tick=5,_alignment_epoch=2,occluder=occluder,
                                    _last_est={'scissors':{'valid':False}},
                                    pending_view_check=check,
                                    jaws_closed=Mock(return_value=True),
                                    rollback_alignment=Mock(return_value=True))
                f = self._fsm(w)
                with patch.object(CutTaskFSM,'supervise',Mock(return_value=mech)), \
                     patch.object(GuidedFSMV24,'supervise',Mock(return_value=False)):
                    self.assertIs(f.supervise(self._obs()),outcome)
                w.rollback_alignment.assert_not_called()

    def test_rollback_restores_only_on_verified_return(self):
        w = object.__new__(GuidedWorldV25)
        w.jaws_closed = Mock(return_value=True)
        w.tool_command,w.at_waypoint = Mock(return_value=True),Mock(return_value=True)
        w.cutter,w.tick,w.advanced,w.event_log = 'psm2',9,.006,[]
        w.trail = ['w0','w1','w2','w3']
        self.assertTrue(w.rollback_alignment(('q0',),2,.004))
        w.tool_command.assert_called_once_with('psm2','q0',10)
        self.assertEqual(w.trail,['w0','w1'])
        self.assertEqual(w.advanced,.004)
        self.assertFalse(w.replaying)
        self.assertEqual(w.event_log,[dict(event='guided_v25_alignment_rollback',tick=9,accepted=True)])
        w2 = object.__new__(GuidedWorldV25)
        w2.jaws_closed = Mock(return_value=True)
        w2.tool_command,w2.at_waypoint = Mock(return_value=True),Mock(return_value=False)
        w2.cutter,w2.tick,w2.advanced,w2.event_log = 'psm2',9,.006,[]
        w2.trail = ['w0','w1','w2','w3']
        self.assertFalse(w2.rollback_alignment(('q0',),2,.004))
        self.assertEqual(w2.trail,['w0','w1','w2','w3'])
        self.assertEqual(w2.advanced,.006)
        self.assertFalse(w2.replaying)
        self.assertEqual(w2.event_log,[dict(event='guided_v25_alignment_rollback',tick=9,accepted=False)])


if __name__=='__main__':
    unittest.main()
