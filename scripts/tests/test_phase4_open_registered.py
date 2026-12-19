"""Preserve the passive baseline, refuse motion on ambiguous observations, verify paired outcomes."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','tests','learn','build')]
import run_phase4_open_registered_v1 as run
import phase4_open_registered_audit as audit
from run_phase4_open_registered_v1 import HOME,ROOT,SLOTS,sha,read,study,dual
from phase4_open_registered import START,END


class RegisteredPlacement(unittest.TestCase):
    def test_paired_controls(self):
        cfg,old = read(run.SPEC),read(run.control.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(cfg['controls'],[run.control.ID]*4)
        self.assertEqual(cfg['physical'],sha(HOME/run.control.ID/'lock.json'))
        self.assertEqual(cfg['scores'],[sha(HOME/run.control.ID/k/'summary.json') for k in ('recovery','dual')])
        self.assertEqual(cfg['parents'],{study.ID:sha(HOME/study.ID/'summary.json')})
        self.assertTrue(read(HOME/study.ID/'summary.json')['screen'])
        self.assertEqual(cfg['comparison_ms'],200)
        self.assertFalse(cfg['independent_trials'] or cfg['qualification'])
        for k in ('radii','calibration','origin','scenarios','uncertainty','offsets','ticks'):
            self.assertEqual(cfg[k],old[k])

    def test_optical_context(self):
        original,previous = dual.repeat.Sequence.__call__,run.replay.subsequent
        self.assertIsNone(dual.LOADING.get())
        with run.optics():
            self.assertIs(dual.repeat.Sequence.__call__,dual.measure)
            self.assertIsNot(run.replay.subsequent,previous)
            with self.assertRaises(ValueError):
                with dual.loading((),dict(bound=False)):
                    self.fail('unbound optical reference')
        self.assertIs(dual.repeat.Sequence.__call__,original)
        self.assertIs(run.replay.subsequent,previous)
        self.assertIsNone(dual.LOADING.get())

    def test_current_wide_confirmation_is_mandatory(self):
        a = dict(authority=False,quiet=True,images=list(range(7)))
        b = dict(a,images=[0,1,2,3,4,7,8])
        c = dict(authority=False,usable=True,images=[0,5,7],ids=['ref','arrival'],current={'rows':[5,6,7]})
        held = {END:dict(ids=c['ids'],open_check=dict(proposal=c),reply=dict(current=c['current']))}
        self.assertTrue(dual.permit({START:a},held,START))
        with self.assertRaises(ValueError):
            dual.permit({END:b},held,END)
        with self.assertRaises(ValueError):
            dual.permit({START:a,END:a},held,END)
        self.assertTrue(dual.permit({START:a,END:b},held,END))
        self.assertFalse(dual.permit({START:a,END:dict(b,quiet=False)},held,END))
        self.assertFalse(dual.permit({START:dict(a,quiet=False),END:b},held,END))
        c['usable'] = False
        self.assertFalse(dual.permit({START:a,END:b},held,END))
        c['ids'] = ['ref','other']
        with self.assertRaises(ValueError):
            dual.permit({START:a,END:b},held,END)

    def test_schedule_preserves_fourth_shutters(self):
        base = audit.dual.session.LATE
        d = dict(recovery=dict(observed=['recovery_0']),dual_evidence={'recovery_0':{}},
                 split_wide_0={},split_wide_1={})
        for n in (2,3):
            for i,k in enumerate(dual.bridge.chain.tags(n)):
                d[k] = {}
                if n==2 or i in base:
                    d['dual_'+k] = {}
        plan = audit.schedule(d)
        self.assertEqual([i for _,_,i in plan],[1,*range(20,28),*(30+i for i in base)])
        del d['dual_'+END]
        with self.assertRaises(ValueError):
            audit.schedule(d)
        self.assertIs(audit.dual.session.LATE,base)

    def test_matched_trajectory_and_exact_third_closure(self):
        p = HOME/run.ID
        d,r = p/'dual',p/'recovery'
        self.assertEqual(sha(d/'summary.json'),'00b3d3fbc6838c13730af1b420e7e9b3d94eeee0d25e276d5ec00a321cfee9ab')
        self.assertEqual(sha(p/'lock.json'),'ffaf22b9456d84fec926e73f1a0bf3e9cf1a71b70c2a933fde8d072fce55330a')
        self.assertEqual(sha(p/'registration.json'),read(p/'lock.json')['registration.json'])
        for q in (r,d,p/'chain',p/'audit',p/'continuation'):
            self.assertEqual(sha(q/'start.json'),read(q/'lock.json')['start'])
        spec = read(d/'start.json')
        for k,h in spec['inputs'].items():
            self.assertEqual(sha(ROOT/k),h,k)
        self.assertEqual(spec['physical'],sha(p/'lock.json'))
        self.assertEqual(spec['chain'],sha(p/'chain/lock.json'))
        self.assertEqual(spec['recovery'],sha(r/'lock.json'))
        self.assertEqual(spec['config'],read(run.SPEC))
        with patch.object(run.bridge,'conditions',run.conditions):
            s = audit.dual.summarize_baseline(read(r/'scores.json'),read(p/'registration.json'))
        self.assertEqual(read(r/'summary.json'),dict(s,physical=spec['physical'],lock=spec['recovery'],
              scores=sha(r/'scores.json'),scorer=sha(Path(run.independent.__file__)),
              timing=sha(Path(run.independent.timing.__file__))))
        self.assertEqual((s['steps'],s['closures'],s['exact'],s['incorrect_requests']),(2121,10,10,0))
        slots = read(d/'scores.json')
        result = audit.summarize(slots)
        self.assertEqual(read(d/'summary.json'),dict(result,lock=sha(d/'lock.json'),
                         scores=sha(d/'scores.json'),recovery_pin=sha(r/'summary.json')))
        self.assertTrue(result['paired_progress'])
        self.assertEqual((result['paired_images'],result['paired_steps'],result['extra_steps']),(218,2015,106))
        self.assertEqual([x['prefix']['additional_steps'] for x in slots.values()],[0,0,53,53])
        self.assertEqual([x['lost'] for x in slots.values()],[10,10,14,14])
        self.assertEqual((result['exact_third'],result['fourth'],result['off_axis']),(2,0,0))
        self.assertFalse(result['complete'] or result['verified'] or result['qualification'])
        for x in list(slots.values())[2:]:
            self.assertEqual(x['error'],'support refused at third_post')
            self.assertEqual(x['steps'],587)
            self.assertTrue(x['opening'][END]['registered'])
            self.assertEqual(x['rows'][-1]['local'],'missing')
            self.assertEqual(x['rows'][-1]['loaded']['right']['action'],'overstretch_veto')
        wrong = deepcopy(slots)
        wrong[SLOTS[2]]['third_cut']['exact'] = False
        self.assertFalse(audit.summarize(wrong)['paired_progress'])
        missing = deepcopy(slots)
        missing[SLOTS[2]]['opening'][END]['fixed'] = False
        with self.assertRaises(ValueError):
            audit.summarize(missing)


if __name__=='__main__':
    unittest.main()
