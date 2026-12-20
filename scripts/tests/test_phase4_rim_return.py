"""Isolated wide process, retained guards and paired release controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_rim_return_v1 as run
import phase4_rim_return_audit as audit
from run_phase4_rim_return_v1 import baseline,trial,ROOT,HOME,read,sha,optical


class RimReturnTests(unittest.TestCase):
    def test_bound_process_and_prior_policy(self):
        cfg = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(cfg['endpoint_parent'],baseline.ID)
        self.assertEqual(cfg['endpoint_parent_pin'],sha(audit.BASE/'summary.json'))
        self.assertEqual(cfg['endpoint_screen_pin'],sha(audit.SCREEN/'summary.json'))
        self.assertEqual(cfg['endpoint_method'],read(audit.SCREEN/'summary.json')['selected'])
        for k,v in read(baseline.SPEC).items():
            if k!='id':
                self.assertEqual(cfg[k],v)
        t = optical.terminal
        before = (trial.ID,t.active,t.validate,t.WORKER,optical.paused.WORKER)
        with run.bound():
            self.assertEqual(trial.ID,run.ID)
            self.assertIs(trial.worker,run.worker)
            self.assertIs(run.surface.Trial,baseline.new.Trial)
            self.assertIs(t.validate,optical.validate)
            with self.assertRaisesRegex(Exception,'unregistered wide reader'),t.active():
                pass
            with patch.object(t,'WORKER',optical.VISIBILITY),t.active():
                self.assertEqual(optical.paused.WORKER,optical.WORKER)
            self.assertEqual(optical.paused.WORKER,before[-1])
        self.assertEqual(before,(trial.ID,t.active,t.validate,t.WORKER,optical.paused.WORKER))

    def test_earlier_pairs_and_unchanged_narrow_are_required(self):
        v = dict(token=[4,37],work=dict(mm=9.),wide_digest='native',wide_hash='input',narrow_hash='detail',
                 narrow=dict(result=dict(mm=9.1)),wide=dict(action='UNKNOWN',wall_ms=1.),accepted=False)
        later = dict(v,wide=dict(action='TARGET_CERT',wall_ms=2.),accepted=True)
        self.assertFalse(audit.matches(v,later))
        self.assertTrue(audit.matches(v,later,True))
        for k in ('token','work','wide_digest','wide_hash','narrow_hash'):
            self.assertFalse(audit.matches(v,dict(later,**{k:None}),True))
        self.assertFalse(audit.matches(v,dict(later,narrow=dict(result=dict(mm=8.9))),True))
        self.assertTrue(audit.matches(v,dict(v,wide=dict(v['wide'],wall_ms=350.))))

    def test_original_projected_and_detail_intervals(self):
        name = baseline.ID+'/probe_2_0/fifth'
        shot = read(audit.SCREEN/'scores.json')[name]
        row = shot['rows'][1]
        self.assertFalse(row['direct']['accepted'])
        proof = dict(row['rim'],front=shot['front'],setting=list(optical.transfer.FIELD),network_mm=row['mm'])
        last = proof['revised']
        x,y,z = shot['work']
        receipt = dict(distal=proof,accepted=True,interval=last['interval'],narrow_interval=shot['narrow'],
                       matched=True,covers=True,wide='TARGET_CERT',narrow='TARGET_CANDIDATE',
                       measurements=[y,x,last['mm'],z])
        self.assertTrue(audit.projection(receipt,shot))
        self.assertFalse(audit.projection(dict(receipt,accepted=False),shot))
        for k,v in [('narrow','UNKNOWN'),('narrow_interval',[9.9,10.]),('wide','BELOW_CERT'),
                    ('covers',False),('matched',False),('interval',[8.6,9.1])]:
            with self.subTest(field=k),self.assertRaises(Exception):
                audit.projection(dict(receipt,**{k:v}),shot)
        for k,v in [('setting',list(optical.transfer.BASE)),('accepted',False),('delta_px',-1.)]:
            with self.subTest(field=k),self.assertRaises(Exception):
                audit.projection(dict(receipt,distal=dict(proof,**{k:v})),shot)
        self.assertFalse(audit.projection(receipt,dict(shot,candidate=False)))


    def test_four_paired_histories_and_release_guards(self):
        p = HOME/run.ID
        self.assertEqual(sha(p/'lock.json'),'f66275c7b4f5a18de52424d0609f40675873a0be73cb7864893906620fa0c5ce')
        self.assertEqual(sha(p/'recovery/summary.json'),'5a1d96911d6075d0dad216b81623fc2e89e5cadca7d74967caf4d397f3f01f34')
        self.assertEqual(sha(p/'dual/summary.json'),'beb1800fe3ffbde7f809240d55bbe39db2970b061b99c483edfcb6e78a293074')
        for k in ('recovery','dual'):
            s = read(p/k/'summary.json')
            self.assertEqual(sha(p/k/'scores.json'),s['scores'])
            self.assertEqual(sha(p/k/'lock.json'),s['lock'])
            self.assertEqual(sha(p/k/'start.json'),read(p/k/'lock.json')['start'])
        for f,digest in read(p/'dual/start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/f),digest)
        root = read(p/'registration.json')
        self.assertEqual(root['binding']['dual_confirmation'],read(run.SPEC))
        for path in (optical.WORKER,Path(optical.__file__),Path(run.__file__),run.SPEC):
            self.assertEqual(root['acquisition_sources'][path.relative_to(ROOT).as_posix()],sha(path))
        rows = read(p/'dual/scores.json')
        recovery = read(p/'recovery/scores.json')
        s = audit.summarize(rows)
        self.assertEqual(s,{k:read(p/'dual/summary.json')[k] for k in s})
        self.assertTrue(s['endpoint_progress'])
        self.assertFalse(s['qualification'] or s['independent_trials'] or s['complete'])
        self.assertEqual([s[k] for k in ('steps','exact_closures','off_axis','endpoint_steps',
            'endpoint_images','earlier_pairs','endpoint_matched','endpoint_retained','endpoint_reproduced',
            'withdrawn','released','verified','endpoint_verified')],[2361,12,0,2331,266,14,4,2,2,2,2,2,2])
        self.assertEqual([v['steps'] for v in rows.values()],[464,483,707,707])
        self.assertEqual([v['lost'] for v in rows.values()],[10,10,18,18])
        for n,r in recovery.items():
            self.assertEqual(trial.independent.verified(r),rows[n]['verified'])
            self.assertEqual(r['prefix']['endpoint'],rows[n]['prefix']['endpoint'])
            self.assertEqual(r['damage']['lost'],rows[n]['lost'])
            if r['released']:
                self.assertTrue(r['verified'] and r['withdrawn'] and len(r['hold'])==34)
                self.assertEqual(r['visits']['fifth'],rows[n]['review']['receipt'])
                for k in ('withdrawn','released','closures','hold','entry'):
                    self.assertFalse(trial.independent.verified(dict(r,**{k:0 if k=='closures'
                                     else {} if k in ('entry','hold') else False})))
                bad = deepcopy(r)
                bad['damage']['events'][-1]['exact'] = False
                self.assertFalse(trial.independent.verified(bad))
        for field in ('motion','contact','interval','support','narrow','projection','timing','release'):
            bad = deepcopy(rows)
            r = bad['probe_2_0']
            v = r['review']['receipt']
            if field=='motion':
                r['prefix']['endpoint']['flags']['commands'] = False
            elif field=='contact':
                r['prefix']['endpoint']['flags']['contacts'] = False
            elif field=='interval':
                v['narrow_interval'] = [9.4,9.5]
            elif field=='support':
                r['passive']['fourth_park']['verified'] = False
            elif field=='narrow':
                v['narrow'] = 'UNKNOWN'
            elif field=='projection':
                v['distal']['measured']['mm'] -= .05
            elif field=='timing':
                r['prefix']['endpoint']['steps'] -= 1
            else:
                r['released'] = False
            with self.subTest(field=field),self.assertRaises(Exception):
                audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
