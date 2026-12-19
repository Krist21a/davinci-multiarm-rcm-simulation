"""Paired controller, stationary witness and independent optical replay invariants."""
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','tests','learn','build')]
import run_phase4_confirmed_rows_v1 as run
import phase4_confirmed_rows_audit as audit
import phase4_confirmed_rows_score as dispatch
import phase4_open_support as arrival
import phase4_open_support_error as errors
import phase4_arrival_refit_screen as depth
from run_phase4_confirmed_rows_v1 import HOME,ROOT,read,sha,SLOTS,dual,study


def samples():
    return next(iter(read(HOME/study.ID/'scores.json')[study.first.still.ID].values()))


class ClosedPlacement(unittest.TestCase):
    def test_paired_only(self):
        cfg,old = read(run.SPEC),read(run.control.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(cfg['controls'],[run.control.ID]*4)
        self.assertEqual(cfg['physical'],sha(HOME/run.control.ID/'lock.json'))
        self.assertEqual(cfg['parents'][study.ID],sha(HOME/study.ID/'summary.json'))
        self.assertEqual(cfg['comparison_ms'],200)
        self.assertFalse(cfg['independent_trials'] or cfg['qualification'])
        for k in ('radii','calibration','origin','scenarios','uncertainty'):
            self.assertEqual(cfg[k],old[k])

    def test_closed_confirmation_order(self):
        a,b = samples()
        start,end = dual.TAGS
        self.assertTrue(dual.permit({start:a},start))
        with self.assertRaises(ValueError):
            dual.permit({start:a},end)
        with self.assertRaises(ValueError):
            dual.permit({start:a,end:a},end)
        log = {start:a,end:b}
        self.assertTrue(dual.permit(log,end))
        b['assessment']['consistent'] = False
        self.assertFalse(dual.permit(log,end))

    def test_an_alarm_requires_the_same_displaced_row(self):
        a,b = samples()
        point = b['tracked']['current']
        ref = deepcopy(point)
        near = {k:dict(reply=dict(current=x['tracked']['current']))
                for k,x in zip(dual.optical.ANCHORS,(a,b),strict=True)}
        # Increase the prior span at all three valid rows. A compatible point must
        # retain the alarm even when the independent estimate is in band.
        for xyz in ref['facts']['xyz'][1:]:
            xyz[0] = [x+.03*(x-y) for x,y in zip(xyz[0],xyz[2],strict=True)]
        ref['current'] = dict(measurement=dict(action='missing'))
        def event(current):
            observed = dict(current,measurement=dict(action='in_band'))
            loaded = dict(current,measurement=dual.span(ref,current))
            return dict(timing=dict(functional=False),initial_reply=ref,
                        adjacent=dict(reply=dict(current=observed),accepted=False,anchored=loaded))
        self.assertEqual(dual.span(ref,point)['action'],'would_pull')
        self.assertFalse(dual.conflict(event(point),near,b['tracked']))
        outlier = deepcopy(point)
        outlier['facts']['xyz'][2][0][0] += .001
        alarm = event(outlier)
        self.assertTrue(dual.conflict(alarm,near,b['tracked']))
        for k in ('overstretch_veto','dispersion','missing'):
            wrong = deepcopy(alarm)
            wrong['adjacent']['reply']['current']['measurement']['action'] = k
            self.assertFalse(dual.conflict(wrong,near,b['tracked']))
        wrong = deepcopy(alarm)
        wrong['adjacent']['anchored']['measurement']['action'] = 'overstretch_veto'
        self.assertFalse(dual.conflict(wrong,near,b['tracked']))
        self.assertFalse(dual.conflict(alarm,near,dict(b['tracked'],incompatible=[dict(row=5)])))

    def test_optical_scope_restored(self):
        old = dual.repeat.Sequence.__call__
        self.assertIs(old,dual.READ)
        with run.optics():
            self.assertIs(dual.repeat.Sequence.__call__,dual.measure)
        self.assertIs(old,dual.repeat.Sequence.__call__)


class FrozenTrial(unittest.TestCase):
    def test_independent_dispatch(self):
        # Both module names refer to the same baseline. Nested dispatch must
        # call the original prefix once and restore the outer comparison.
        original = audit.baseline.prefix
        def once(*args):
            return audit.baseline.prefix
        with patch.object(dispatch,'CHECK',once),patch.object(audit.baseline,'prefix',dispatch.paired):
            self.assertIs(dispatch.paired(None,None,None),original)
            self.assertIs(audit.baseline.prefix,dispatch.paired)
        self.assertIs(original,audit.baseline.prefix)

    def test_closed_loop_results(self):
        p = HOME/run.ID
        dual_dir,r = p/'dual',p/'recovery'
        self.assertEqual(sha(dual_dir/'summary.json'),arrival.PIN)
        self.assertEqual(sha(p/'lock.json'),'cd1d91654e632c8daa4179d60141beb69178f517bd17d0f7ec67e6873a233e84')
        self.assertEqual(sha(p/'registration.json'),read(p/'lock.json')['registration.json'])
        for q in (dual_dir,r,p/'chain',p/'audit',p/'continuation'):
            self.assertEqual(sha(q/'start.json'),read(q/'lock.json')['start'])
        self.assertEqual(read(r/'dispatch.json'),dict(original=sha(Path(audit.__file__)),
            adapter=sha(Path(dispatch.__file__)),optical=sha(dual_dir/'lock.json'),summary=sha(r/'summary.json')))
        spec = read(dual_dir/'start.json')
        for k,h in spec['inputs'].items():
            self.assertEqual(sha(ROOT/k),h,k)
        self.assertEqual(spec['physical'],sha(p/'lock.json'))
        self.assertEqual(spec['chain'],sha(p/'chain/lock.json'))
        self.assertEqual(spec['recovery'],sha(r/'lock.json'))
        self.assertEqual(spec['config'],read(run.SPEC))
        slots = read(dual_dir/'scores.json')
        report = audit.summarize(slots)
        self.assertEqual(read(dual_dir/'summary.json'),dict(report,lock=sha(dual_dir/'lock.json'),
                         scores=sha(dual_dir/'scores.json'),recovery_pin=sha(r/'summary.json')))
        self.assertEqual(report['matched'],4)
        self.assertEqual((report['selected'],report['confirmed_placements'],report['advanced']),(4,2,2))
        self.assertEqual((report['third'],report['verified'],report['off_axis']),(0,0,0))
        self.assertFalse(report['qualification'] or report['independent_trials'] or report['complete'])
        self.assertEqual([v['prefix']['additional_steps'] for v in slots.values()],[0,0,19,19])
        self.assertEqual(sum(v['prefix']['images'] for v in slots.values()),158)
        self.assertTrue(all(v['lost']==10 and v['closures']==2 for v in slots.values()))
        for v in list(slots.values())[2:]:
            self.assertEqual([q['tick'] for q in v['stationary_rows'].values()],[515,516])
            self.assertEqual(v['steps'],534)
            self.assertEqual(v['error'],'support refused at third_arrival')
        batch = read(p/'registration.json')
        history = read(r/'scores.json')
        with patch.object(run.bridge,'conditions',run.conditions):
            s = audit.dual.summarize_baseline(history,batch)
        self.assertEqual(read(r/'summary.json'),dict(s,physical=spec['physical'],lock=spec['recovery'],
              scores=sha(r/'scores.json'),scorer=sha(Path(run.independent.__file__)),
              timing=sha(Path(run.independent.timing.__file__))))
        self.assertEqual((s['steps'],s['closures'],s['exact'],s['incorrect_requests']),(2015,8,8,0))
        bad = deepcopy(slots)
        bad[SLOTS[2]]['stationary_rows']['third_stage']['fixed'] = False
        with self.assertRaises(ValueError):
            audit.summarize(bad)

    def test_open_endpoint_remains_refused(self):
        for module,pin in ((arrival,errors.PIN),(errors,depth.PIN),
                           (depth,'e343dac7f05ead1b8d7ab85dcd86f9076206ee9423f7dc68dc33cf5bb60c4d7b')):
            p = HOME/module.ID
            self.assertEqual(sha(p/'summary.json'),pin)
            for k,h in read(p/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/k),h,k)
            result = module.summarize(read(p/'scores.json'))
            if module is errors:
                extra = dict(start=sha(p/'start.json'))
                self.assertEqual(result['histories'],1)
                self.assertEqual(result['groups']['relative']['incorrect'],6)
            else:
                extra = dict(lock=sha(p/'lock.json'))
                self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
            self.assertEqual(read(p/'summary.json'),dict(result,**extra,scores=sha(p/'scores.json')))
            self.assertFalse(result['authority'] or result['qualification'] or result['independent_trials'])
        cases = read(HOME/arrival.ID/'scores.json')
        self.assertEqual(arrival.summarize(cases)['confirmed_locally'],0)
        for v in cases.values():
            self.assertTrue(v['fixed'] and v['same'] and v['agree'] and v['geometry'][arrival.END]['observed'])
            self.assertFalse(v['wide'] or v['original']['agrees'])
            self.assertEqual(v['wrong'][0]['row'],6)
        cases[run.SLOTS[2]]['wide'] = True
        with self.assertRaises(ValueError):
            arrival.summarize(cases)
        self.assertFalse(result['passing'])
        self.assertEqual(max(x['correct'] for x in result['groups']['open'].values()),10)
        self.assertTrue(all(x['false_normal']==2 for x in result['groups']['closed'].values()))


if __name__=='__main__':
    unittest.main()
