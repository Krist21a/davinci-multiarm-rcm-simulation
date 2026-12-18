"""No movement after passive completion, and two actual in-band replies before confirmation."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
from test_phase4_recovery_hold import REF,START,next_sample,observation
import phase4_recovery_confirmation as candidate
import phase4_passive_confirmation as history


class ConfirmedSupport(unittest.TestCase):
    def setUp(self):
        self.policy = candidate.Recovery(REF,START)

    def deliver(self,i,error):
        now = next_sample(self.policy.last)
        return self.policy.consume(observation(i,error),now,now)

    def test_two_in_band_is_stricter_than_two_no_pull(self):
        for errors in ((-.147,-.115),(-.115,-.147),(-.147,-.147)):
            self.setUp()
            for i,e in enumerate(errors):
                result = self.deliver(i,e)
                self.assertFalse(self.policy.done)
                self.assertFalse(result['micro_m'])
            self.assertTrue(self.policy.passive_only)
            if errors[-1]<-.12:
                self.assertEqual(self.deliver(2,0.)['transition'],'CONFIRM_SECOND_READ')
            self.assertEqual(self.deliver(3,.01)['transition'],'COMPLETE')
            self.assertEqual((self.policy.travel,self.policy.updates),(0.,0))
            with self.assertRaises(ValueError):
                self.deliver(4,0.)

    def test_exhaustion_and_new_motion_stay_stopped(self):
        for i in range(8):
            self.assertEqual(self.deliver(i,-.19)['transition'],'OBSERVE_NO_PULL')
        with self.assertRaisesRegex(ValueError,'budget'):
            self.deliver(8,0.)
        self.setUp()
        self.deliver(0,-.14)
        self.deliver(1,.01)
        with self.assertRaisesRegex(ValueError,'no actuation'):
            self.deliver(2,.4)
        self.assertIsNone(self.policy.pending)
        self.assertTrue(self.policy.stopped)
        with self.assertRaises(ValueError):
            self.deliver(3,0.)

    def test_active_veto_and_stale_input_still_stop(self):
        command = self.deliver(0,.4)
        self.assertEqual(command['transition'],'RECOVER_TENSION')
        self.policy.execute(command,self.policy.last,lambda step,s:next_sample(s,True))
        with self.assertRaisesRegex(ValueError,'overstretch after active'):
            self.deliver(1,-.14)
        self.setUp()
        self.deliver(0,-.147)
        self.deliver(1,0.)
        with self.assertRaisesRegex(ValueError,'reused'):
            self.deliver(1,0.)
        self.assertTrue(self.policy.stopped)

    def test_active_commands_and_confirmations_reproduce_baseline(self):
        old = candidate.Baseline(REF,START)
        for i,e in enumerate([.6,.45,.1,.09]):
            answer = self.deliver(i,e)
            now = next_sample(old.last)
            original = old.consume(observation(i,e),now,now)
            self.assertEqual(answer,original)
            if original['micro_m']:
                for policy in (old,self.policy):
                    policy.execute(answer,now,lambda step,s:next_sample(s,True))
        self.assertTrue(self.policy.done)
        self.assertEqual((self.policy.updates,self.policy.travel),(old.updates,old.travel))

    def test_replay_is_limited_to_observed_frames(self):
        root = history.HOME/history.ID
        self.assertEqual(history.sha(root/'summary.json'),'b188e5ce11bf27d1ebd76233d7ea193b0950e1f05fae0c70f56fa8c512cf1676')
        self.assertEqual(history.plan(),history.read(root/'start.json'))
        rows = history.read(root/'scores.json')
        s = history.read(root/'summary.json')
        self.assertEqual(s,dict(history.summarize(rows),start=history.sha(root/'start.json'),
                                scores=history.sha(root/'scores.json')))
        self.assertEqual((s['slots'],s['available'],s['baseline_complete'],s['two_in_band_complete'],
                          s['physically_confirmed'],s['agreement']),(20,5,5,4,4,5))
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trajectories'])
        rows['phase4_relax_probe_v6'][history.SLOTS[0]][-1]['current'] = 'COMPLETE'
        with self.assertRaisesRegex(ValueError,'unbound support verdict'):
            history.summarize(rows)
