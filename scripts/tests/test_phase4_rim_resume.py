"""Scope and provenance of the fourth-approach support substitution."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_rim_resume_v1 as run
import phase4_rim_resume_audit as audit
from run_phase4_rim_resume_v1 import HOME,ROOT,read,sha,live
import phase4_rim_pair as pair
import phase4_stationary_rays_audit as rays
import numpy as np


class GuardTests(unittest.TestCase):
    def test_registration_inherits_every_parent_setting(self):
        old = read(run.first.SPEC)
        new = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(sha(run.first.SPEC),run.first.PIN)
        self.assertTrue(all(new[k]==v for k,v in old.items() if k!='id'))
        self.assertEqual(new['rim_parent'],old['id'])
        self.assertEqual(new['rim_parent_pin'],sha(HOME/old['id']/'dual/summary.json'))
        self.assertEqual(new['rim_screen_pin'],sha(HOME/new['rim_screen']/'summary.json'))
        self.assertFalse(new['qualification'] or new['independent_trials'])
        self.assertEqual(new['comparison_ms'],200)

    def test_reader_binding_and_original_are_isolated(self):
        old = run.surface.measure,run.surface.Trial,run.local.observe
        with run.bound():
            self.assertIs(run.surface.Trial,live.Trial)
            self.assertIs(run.surface.measure,live.measure)
            self.assertIs(run.local.observe,run.fixed.observe)
            self.assertEqual(run.trial.ID,run.ID)
        self.assertEqual(old,(run.surface.measure,run.surface.Trial,run.local.observe))

    def test_no_substitution_at_opening_or_closure_or_without_return_pair(self):
        self.assertEqual(tuple(live.TAGS),('fourth_near','fourth_confirm','fourth_stage','fourth_settled'))
        original = {'timing':{'functional':False}}
        with patch.object(live.fixed,'measure',return_value=(None,None,original)), \
                patch.object(live.prior,'missing',return_value=True),patch.object(live,'local_check') as check:
            for i in (0,1,2,3,4,5,6,7,12,13,14,15,8,9,10,11):
                refs = dict.fromkeys(live.RETURNS if i<8 or i>=12 else live.RETURNS[:1])
                seq = SimpleNamespace(index=i+1,returns=refs,pooled=True)
                self.assertIs(live.measure(seq,None,None,None,None,True)[2],original)
            check.assert_not_called()

    def test_conflict_or_available_primary_does_not_enter_fallback(self):
        original = dict(reply={'action':'overstretch'})
        seq = SimpleNamespace(index=9,returns=dict.fromkeys(live.RETURNS),pooled=True)
        with patch.object(live.fixed,'measure',return_value=(None,None,original)), \
                patch.object(live.prior,'missing',return_value=False),patch.object(live,'local_check') as check:
            self.assertIs(live.measure(seq,None,None,None,None,True)[2],original)
            check.assert_not_called()

    def test_recheck_and_existing_lip_veto_remain_binding(self):
        p = HOME/'phase4_fourth_return_transfer_v1'/'scores.json'
        item = read(p)['probe_2_0']
        record = dict(pair=item['wide'],stationary={k:q['stationary'] for k,q in item['checks'].items()},
                      authority=False)
        self.assertFalse(record['pair']['accepted'] or record['pair']['bank']['available'])
        with patch.object(live.previous,'decision',return_value=False),patch.object(live.witness,'recheck') as test:
            test.return_value = True
            self.assertTrue(live.decision(record,[]))
            test.return_value = False
            self.assertFalse(live.decision(record,[]))
            test.return_value = True
            changed = deepcopy(record)
            changed['pair']['bank']['available'] = True
            self.assertFalse(live.decision(changed,[]))
            for k in live.RETURNS:
                bad = deepcopy(record)
                bad['stationary'][k]['images'][1] = 'changed'
                with self.assertRaises(ValueError):
                    live.decision(bad,[])
                bad = deepcopy(record)
                bad['stationary'][k]['bracket'] = False
                with self.assertRaises(ValueError):
                    live.decision(bad,[])

    def test_missing_paired_check_stops_execution(self):
        k = live.TAGS[0]
        d = dict(cycles={'3':dict(hold={k:dict(rim_check={})})})
        with self.assertRaises(ValueError):
            live.verify(d)

    def test_camera_pose_at_each_review_must_match_the_preceding_return(self):
        a,b,c = [dict(cam_t=[0.,0.,q]) for q in (1.,1.+1.e-15,1.+2.e-15)]
        def view(x,y,t,tag):
            return dict(returned=y,guards=[dict(actual=x),dict(actual=y)],stamp=t,accepted=True,
                        sensor=5,render_targets={'wide':6},work=dict(digest=tag))
        d = dict(third=view(None,a,20.,'second'),fourth=view(a,b,31.,'third'),fifth=view(b,c,39.,'fourth'),
                 second_park=dict(steps=353,stamp=20.),third_park=dict(stamp=31.),
                 fourth_park=dict(stamp=39.,digest='fourth'),before_fourth=a,before_fifth=b,station_audit=c,
                 cycles={'2':dict(work=dict(digest='third')),'3':dict(work=dict(digest='fourth'))})
        audit.review(d)
        for k,v in [('station_audit',a),('before_fifth',a),('before_fourth',b),
                    ('fourth_park',dict(stamp=39.,digest='third'))]:
            with self.assertRaises(ValueError):
                audit.review(dict(d,**{k:v}))


class IndependentTests(unittest.TestCase):
    def test_motion_comparison_and_material_verification(self):
        p = HOME/run.ID
        self.assertEqual(sha(p/'dual/summary.json'),'eda645a99799ac8bb0a5fba012980fac0c6b4b49c90e1efbeb3b45a98b81feba')
        for k in ('dual','recovery'):
            report = read(p/k/'summary.json')
            self.assertEqual(report['lock'],sha(p/k/'lock.json'))
            self.assertEqual(report['scores'],sha(p/k/'scores.json'))
        r = read(p/'dual/summary.json')
        self.assertEqual(r['recovery_pin'],sha(p/'recovery/summary.json'))
        self.assertEqual(sha(p/'lock.json'),pair.RAW)
        self.assertEqual(sha(p/'recovery/lock.json'),pair.PRIMARY)
        self.assertEqual(sha(p/'dual/lock.json'),pair.OPTICAL)
        for path,digest in read(p/'dual/start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),digest)
        data = read(p/'dual/scores.json')
        self.assertEqual(dict(audit.summarize(data),lock=r['lock'],scores=r['scores'],recovery_pin=r['recovery_pin']),r)
        self.assertEqual([r['steps'] for r in data.values()],[464,483,604,604])
        self.assertEqual((r['rim_matched'],r['rim_steps'],r['rim_images']),(4,2153,234))
        self.assertEqual((r['rim_verified'],r['rim_errors'],r['rim_refused']),(2,0,2))
        self.assertEqual((r['verified'],r['off_axis'],r['fourth']),(0,0,0))
        for case in ('tick','loaded','stale','prefix','veto'):
            bad = deepcopy(data)
            record = bad['probe_2_0']
            before,after = [record['rim'][k] for k in live.TAGS[:2]]
            if case=='tick':
                before['tick'] += 1
            elif case=='loaded':
                before['references']['third_park']['left']['action'] = 'overstretch'
            elif case=='stale':
                before['images'] = after['images']
            elif case=='prefix':
                record['prefix']['rim']['flags']['returns'] = False
            else:
                after['accepted'] = True
            with self.assertRaises(ValueError):
                audit.summarize(bad)

    def test_optical_screens_keep_failures_and_reproduced_histories(self):
        for module,pin in ((pair,'18a7f65bccbc6e42b5dba4ca880dfc7844b0aa1bed9338dba9b571541f01aeee'),
                           (rays,'bea9ffef7e278bd8666e7f9b62e89d3cc31cf2860875f443e96267465c5c214a')):
            p = HOME/module.ID
            self.assertEqual(sha(p/'summary.json'),pin)
            r = read(p/'summary.json')
            self.assertEqual(r['scores'],sha(p/'scores.json'))
            self.assertEqual(r['lock'],sha(p/'lock.json'))
            self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
            for f,h in read(p/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/f),h)
            actual = module.summarize(read(p/'scores.json'))
            self.assertEqual(actual,{k:r[k] for k in actual})
            self.assertFalse(r['authority'] or r['qualification'] or r['independent_trials'])
            self.assertEqual(r['screen'],module is rays)
        groups = r['groups']
        self.assertEqual([x['n'] for x in groups.values()],[20,49,8,4,2])
        self.assertEqual(groups['excursion']['joint'],0)
        self.assertEqual(groups['ordinary']['local'],0)
        self.assertEqual(groups['candidate']['histories'],1)
        self.assertEqual(groups['candidate']['joint'],2)
        self.assertEqual(read(HOME/pair.ID/'summary.json')['modes'],{'fixed':1,'pooled':0})

    def test_depth_is_remeasured_with_no_fallback_to_previous_image(self):
        point = np.array([.001,.002,.092])
        with patch.object(rays.eye,'endpoint',side_effect=[point,None]):
            self.assertIsNone(rays.eye.hit('old','new',point))
        for distance in (.0001,.0002):
            current = point*(1.+distance/np.linalg.norm(point))
            with patch.object(rays.eye,'endpoint',side_effect=[point,current]):
                m = rays.eye.hit('old','new',point)
            self.assertEqual(m['accepted'],distance<.00012)
            self.assertEqual(m['current'],current.tolist())

    def test_one_failed_station_or_wrong_paired_evidence_blocks_screen(self):
        data = read(HOME/rays.ID/'scores.json')
        item = data[run.ID]['probe_3_0'][0]
        item['gate'] = False
        self.assertFalse(rays.summarize(data)['screen'])
        item['test']['stations'][0]['hit']['errors_mm'][1] = .2
        with self.assertRaises(ValueError):
            rays.summarize(data)


if __name__=='__main__':
    unittest.main()
