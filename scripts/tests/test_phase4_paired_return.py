"""Keep the paired branch out of ordinary decisions and account for its actual use."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock,patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_paired_return as channel
import phase4_paired_return_audit as audit
from phase4_paired_return import CHOICE


def response(action):
    return dict(current=dict(measurement=dict(action=action)),wall_samples=[1])


class PairedReturn(unittest.TestCase):
    def test_measured_current_veto_or_pass(self):
        for action in ('would_pull','dispersion','overstretch_veto','in_band'):
            call = Mock(side_effect=[response(action),response('missing')])
            with patch.object(channel.pair,'compare') as pair:
                denied = []
                read = channel.Optical(call).final('previous',denied)
                original = read(CHOICE,('anchor','current'))
                self.assertEqual(original['current']['measurement']['action'],action)
                self.assertNotIn('wall_samples',original)
                self.assertNotIn('wall_samples',read(CHOICE,('previous','current')))
                self.assertEqual(call.call_count,2)
                pair.assert_not_called()
                self.assertFalse(denied)

    def test_one_ray_and_two_ray_paths(self):
        for previous in ('in_band','missing','would_pull'):
            call = Mock(side_effect=[response('missing'),response(previous),response('in_band'),
                                     response('in_band')])
            denied = []
            with (patch.object(channel.source.sensor.optics,'fingerprint',side_effect=['A'*64,'B'*64,'C'*64]),
                  patch.object(channel.single,'replace',side_effect=ValueError('no single')) as one,
                  patch.object(channel.pair,'compare',side_effect=ValueError('no pair')) as both):
                read = channel.Optical(call).final('post',denied)
                result = read(CHOICE,('anchor','park'))
                self.assertEqual(result['current']['measurement']['action'],'missing')
                self.assertEqual(len(denied),1)
                if previous=='missing':
                    one.assert_not_called()
                    both.assert_called_once()
                    self.assertEqual(call.call_args.args,(CHOICE,('park','post')))
                    self.assertEqual(denied[0]['wall_refusal'],'no pair')
                else:
                    both.assert_not_called()
                    one.assert_called_once()
                    self.assertEqual(denied[0]['wall_refusal'],'no single')

    def test_scope_and_repeated_input(self):
        original = channel.single.Optical
        with channel.development():
            self.assertIs(channel.single.Optical,channel.Optical)
            with patch.object(channel.source.sensor.optics,'fingerprint',return_value='A'*64):
                read = channel.Optical(lambda *_:response('missing')).final('same',[])
                with self.assertRaises(ValueError):
                    read(CHOICE,('anchor','same'))
        self.assertIs(channel.single.Optical,original)

    def test_counts_require_matching_confirmations(self):
        ids = [x*64 for x in 'abc']
        item = dict(ids=ids[::2],rows=[5,6,7],verified=True,
                    passive=dict(accepted=True,requested_m=0.),
                    paired_wall=dict(ids=ids,row=5,before_mm=.04,after_mm=.05))
        prev = dict(ids=ids[:2],verified=True,passive=dict(accepted=True))
        rows = dict(trial=dict(verified=False,hold={audit.POST:prev,audit.PARK:item}))
        with patch.object(audit.baseline,'summarize',return_value={}):
            report = audit.summarize(rows,{})
            self.assertEqual((report['paired_wall_used'],report['paired_wall_verified'],
                              report['paired_wall_completed']),(1,1,0))
            for field,value in [('ids',ids[::-1]),('after_mm',.13),('row',4)]:
                bad = deepcopy(rows)
                bad['trial']['hold'][audit.PARK]['paired_wall'][field] = value
                with self.assertRaises(ValueError):
                    audit.summarize(bad,{})
