"""Regress temporal binding, retrace guards and fail-closed behavior of the P1 post-bite experiment."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_first_review as live
from run_phase4_first_review import grade,read,sha,review,bind


def snapshot(serial,steps,stamp,span):
    token = f'{serial:064x}'
    result = dict(jaw='closed' if span else 'open',observed=True,digest=token,bound=True)
    if span:
        result.update(angle=.1,far_m=[0.,0.,.14],front_m=[0.,0.,.14-span*.001],span_mm=span)
    return dict(stamp=stamp,digest=token,steps=steps,consumed=True,ms=120.,q=[0.]*6,jaws=[0.,0.],
                shutter=dict(stamp=stamp,sensor=7,serial=serial),
                call=dict(ms=52.,late=False,result=result))


def example():
    arrival = snapshot(3,144,7.2,11.)
    post = snapshot(11,248,12.4,110./13.)
    park = snapshot(12,249,12.45,110./13.)
    for row in (post,park):
        row['mm'] = 13.*(1.-review.gauge.distance(row['call']['result']['far_m'],
                                                   row['call']['result']['front_m'])/
                         review.gauge.distance(arrival['call']['result']['far_m'],
                                               arrival['call']['result']['front_m']))
    return dict(observations=dict(arrival=arrival),anchor=arrival['call'],pair=dict(sensor=7),
                advanced=snapshot(10,195,9.75,None),bite=dict(stamp=10.15),post=post,park=park)


class FirstReview(unittest.TestCase):
    def test_only_reverse_accepted_closed_trail(self):
        moves = [dict(q=[float(i)]*6,accepted=True,closed=i<4) for i in range(1,5)]
        rows = {k:dict(consumed=True,steps=s,decision=dict(goal_q=m['q'].copy()))
                for k,s,m in zip(reversed(review.ORDER),(129,145,161),moves[:3],strict=True)}
        self.assertEqual([q.tolist() for q in review.reverse(rows,moves)],[m['q'] for m in moves[2::-1]])
        for i,key,value in ((0,'closed',False),(1,'accepted',False),(2,'q',[0.]*6),(3,'closed',True)):
            changed = deepcopy(moves)
            changed[i][key] = value
            with self.assertRaises(bind.fsm.Stop):
                review.reverse(rows,changed)
        with self.assertRaises(bind.fsm.Stop):
            review.reverse(rows,moves+moves[:1])

    def test_native_ticket_expires_on_first_call(self):
        w = object.__new__(live.World)
        w.index,w.cutter,w.view = dict(psm2=2,ecm=4),'psm2','ecm'
        w.bitten = w.spent = w.advanced = True
        w.armed_verb = None
        w.sim = SimpleNamespace(getSimulationTime=lambda:10.)
        q = (2,1.,2.,3.,4.,5.,6.)
        with patch.object(live.sync.monitor.Synchronous,'call',return_value=True) as send:
            for t,arg in ((9.,q),(10.,(1,*q[1:])),(10.,(2,*reversed(q[1:])))):
                w.permit = (0,'setToolPose',q,t)
                with self.assertRaises(ValueError):
                    w.call('setToolPose',*arg)
                self.assertIsNone(w.permit)
                self.assertEqual(w.position,0)
            for name,arg in (('setGrip',(2,.5)),('setRCMTarget',(4,0.,0.,.08)),('setToolPose',q)):
                with self.assertRaises(ValueError):
                    w.call(name,*arg)
            send.assert_not_called()
            w.permit = (0,'setToolPose',q,10.)
            self.assertTrue(w.call('setToolPose',*q))
            with self.assertRaises(ValueError):
                w.call('setToolPose',*q)
            send.assert_called_once_with(w,'setToolPose',*q)

    def test_secondary_uses_two_distinct_closed_frames(self):
        log = example()
        live_work = review.witness(log)
        self.assertAlmostEqual(live_work['mm'],3.)
        self.assertEqual(live_work['post_digest'],log['post']['digest'])
        self.assertEqual(live_work['digest'],log['park']['digest'])
        for key,field,value in (('park','stamp',12.4),('park','digest',log['post']['digest']),
                                ('post','mm',2.),('post','consumed',False),('park','jaws',[.5,.5]),
                                ('park','q',[.001]*6),('post','ms',200.01),('advanced','steps',194)):
            changed = deepcopy(log)
            changed[key][field] = value
            with self.subTest(key=key,field=field),self.assertRaises((bind.fsm.Stop,ValueError)):
                review.witness(changed)

    def test_stale_anchor_or_sensor_is_refused(self):
        for field,value in (('digest','0'*64),('bound',False),('span_mm',10.8),('jaw','open')):
            log = example()
            log['anchor']['result'][field] = value
            with self.assertRaises((bind.fsm.Stop,ValueError)):
                review.witness(log)
        log = example()
        log['park']['shutter']['sensor'] = 8
        with self.assertRaises(bind.fsm.Stop):
            review.witness(log)

    def test_paired_review_consumes_real_history_and_current_witness(self):
        import test_phase4_entry_bind as entry
        import test_phase4_review_veto as synthetic

        def history():
            veto = bind.host.Veto(synthetic.MODELS,synthetic.CFG)
            bind.checked(veto,entry.pair())
            synthetic.advance(veto)
            return veto

        current = review.witness(example())
        packet = synthetic.example(1)
        first = entry.pair()
        wide = dict(packet['row'],epoch=1,tick=13,ecm=first['pose'],R=first['cam_R'],t=first['cam_t'],
                    focal=bind.host.K[2],post_bite_mm=current['post_mm'])
        pair = dict(first,work=current,token=[1,13],stamp=current['stamp'],wide=wide,narrow=packet['call'],
                    wide_digest='a'*64,wide_hash=packet['wide_hash'],narrow_hash=packet['narrow_hash'],
                    frames=dict(wide=dict(digest='a'*64),narrow=dict(digest=packet['narrow_hash'])))
        veto = history()
        self.assertEqual(review.reconcile(veto,pair,current).status,'BELOW_CERT')
        with self.assertRaises(bind.fsm.Stop):
            review.reconcile(veto,pair,current)
        for key,value in (('sensor',8),('token',[1,12]),('stamp',12.4),('wide_digest',current['digest']),
                          ('narrow_hash',first['narrow_hash']),('wide_hash',first['wide_hash']),
                          ('work',dict(current,mm=9.)),('acquisition_ms',[90.,200.001]),('processing_ms',50.),
                          ('wide',dict(wide,post_bite_mm=None)),('wide',dict(wide,attempt_at_pause=2))):
            with self.subTest(key=key),self.assertRaises(bind.fsm.Stop):
                review.reconcile(history(),dict(pair,**{key:value}),current)
        missing = bind.host.Veto(synthetic.MODELS,synthetic.CFG)
        with self.assertRaises(bind.fsm.Stop):
            review.reconcile(missing,pair,current)

    def test_lens_order_and_second_visit(self):
        code = live.script().decode()
        self.assertIn('local required = {3,3,12,12}',code)
        self.assertIn('seq==serial+1 and seq<=12)',code)
        self.assertIn('local paired = seq%2==0',code)
        self.assertEqual(sha(live.SPEC),live.PIN)
        with self.assertRaises(ValueError):
            live.single_session({},10)
        for sequence in (1,2,5,6):
            with self.assertRaises(ValueError):
                live.post_receipt({},1,10.,sequence)

    def test_rebuilt_skin_does_not_change_the_optical_setup(self):
        import phase4_first_review_surface as surface
        losses = [[i,i+d] for i in (11,35,59) for d in (1,25)]
        self.assertEqual(surface.skin_counts([]),[1196,144])
        self.assertEqual(surface.skin_counts(losses),[1184,156])
        before = dict(removed=['psm2_TipMarker'],axis_spheres=0,sheet={'u':[1.,0.,0.]},
                      tcp_proxy=False,skins=[1196,144])
        after = dict(before,skins=[1184,156])
        surface.static(before,after)
        for k,value in (('axis_spheres',1),('sheet',{}),('tcp_proxy',True),('removed',[]),
                        ('skins',[0,156]),('skins',[1184]),('skins',[1183,156])):
            with self.subTest(field=k),self.assertRaises(ValueError):
                surface.static(before,dict(after,**{k:value}))

    def test_passive_readers_do_not_overrule_the_live_veto(self):
        import phase4_first_review_pixels as diag
        base = diag.HOME/diag.ID
        start,lock,report,raw,scores = [read(base/(key+'.json')) for key in
                                         ('start','lock','summary','predictions','scores')]
        study = diag.HOME/diag.trial.ID
        reference = read(study/'audit/scores.json')
        self.assertEqual(start['physical'],sha(study/'lock.json'))
        self.assertEqual(start['calibration'],sha(diag.CAL))
        self.assertEqual(start['protocol'],diag.trial.PIN)
        self.assertEqual(sha(base/'lock.json'),report['lock'])
        self.assertEqual(sha(base/'start.json'),lock['start'])
        self.assertEqual(sha(base/'predictions.json'),lock['predictions'])
        self.assertEqual(sha(base/'scores.json'),report['scores'])
        self.assertEqual(sha(study/'audit/scores.json'),report['reference'])
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        for k,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        self.assertEqual(list(raw),start['methods'])
        for name,results in raw.items():
            self.assertEqual(list(results),live.SLOTS)
            for slot,item in results.items():
                self.assertEqual(item['mm'],diag.distance(item['frames'],read(diag.CAL)['axis']))
                self.assertEqual(diag.grade(item,reference[slot]),scores[name][slot])
                broken = deepcopy(item)
                broken['frames'].pop('park',None)
                self.assertIsNone(diag.distance(broken['frames'],read(diag.CAL)['axis']))
                self.assertFalse(diag.grade(broken,reference[slot])['passed'])
                if 'arrival' in item['frames']:
                    invalid = deepcopy(item)
                    invalid['frames']['arrival']['adverse']['result']['surface']='CONTINUOUS'
                    self.assertFalse(diag.grade(invalid,reference[slot])['passed'])
                pair = reference[slot]['second']
                self.assertEqual(report['live'][slot]['accepted'],bool(pair and pair['accepted']))
            for key in ('controls','exact','agree','intact','gap','passed'):
                self.assertEqual(report['stats'][name][key],sum(s[key] for s in scores[name].values()))

    def test_first_attempts_preserve_every_refusal(self):
        import run_phase4_first_review as initial
        self.archive(initial)

    def test_second_experiment_uses_new_noise(self):
        import run_phase4_first_review_v2 as revised
        self.assertEqual(read(revised.SPEC)['prior_stops'],sha(live.HOME/live.ID/'audit/summary.json'))
        self.assertGreaterEqual(read(revised.SPEC)['seed_base'],read(live.SPEC)['seed_base']+4)
        self.archive(revised)

    def archive(self,live):
        folder = live.HOME/live.ID
        batch,physical,start,proof,scores,report = [read(folder/(k+'.json')) for k in
             ('registration','lock','audit/start','audit/lock','audit/scores','audit/summary')]
        self.assertEqual(live.PIN,sha(live.SPEC))
        self.assertEqual(batch['binding'],read(live.SPEC))
        self.assertEqual(start['protocol'],batch['binding'])
        self.assertEqual(batch['acquisition_sources'],start['sources'])
        baseline = read(live.HOME/'phase4_first_bite_v1/registration.json')
        self.assertEqual(batch['controllers'],baseline['controllers'])
        self.assertEqual(batch['shutter'],physical['combined.lua'])
        self.assertEqual(sha(folder/'registration.json'),start['registration'])
        self.assertEqual(physical['registration.json'],start['registration'])
        self.assertEqual(start['lock'],sha(folder/'lock.json'))
        self.assertEqual(start['lock'],report['physical'])
        self.assertEqual(sha(folder/'audit/start.json'),proof['start'])
        self.assertEqual(sha(folder/'audit/lock.json'),report['lock'])
        self.assertEqual(sha(folder/'audit/scores.json'),report['scores'])
        self.assertEqual(list(scores),live.SLOTS)
        for k,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        for k,v in grade.summarize(scores).items():
            self.assertEqual(report[k],v)
        self.assertFalse(report['cut_authority'] or report['qualification'] or report['advance_authority'])
        self.assertEqual(batch['shutter'],sha256(live.script()).hexdigest())
        ok = report['review_passed'] and report['excursion_timely']==report['second_excursion_timely']==4
        self.assertEqual(report['passed'],ok)
        for name,g in scores.items():
            self.assertIn(name+'/uncut.json',physical)
            self.assertIn(name+'/final.json',physical)
            self.assertEqual(bool(g['arrival']),name+'/advanced.npz' in physical)
            self.assertEqual(g['closures'],int(g['bite'] is not None))
            if g['bite'] is not None:
                evidence = g['bite']
                if live.ID=='phase4_first_review_v1':
                    self.assertEqual(g['support']['steps'],203)
                    self.assertEqual(g['retraced'],0)
                    self.assertEqual(g['outcome'],'rejected')
                    self.assertEqual(g['error'],'stale closed trail')
                    self.assertFalse(g['parked'] or g['second'])
                else:
                    self.assertIn(g['support']['steps'],(248,249))
                    self.assertEqual(g['retraced'],3)
                    self.assertEqual(g['skin_counts']['before'],[1196,144])
                    self.assertEqual(g['skin_counts']['after'],live.grade.skin_counts(evidence['lost']))
                self.assertEqual('park' in g['parked'],g['support']['steps']==249)
                for key,row in g['parked'].items():
                    self.assertIn(name+'/'+key+'.npz',physical)
                    if row['passed']:
                        self.assertTrue(row['accepted'] and row['matched'])
                        self.assertLessEqual(abs(row['mm']-3.),.8)
                        self.assertLessEqual(row['ms'],200.)
                pair = g['second']
                if pair:
                    self.assertEqual(list(g['parked']),['post','park'])
                    self.assertEqual(pair['guards'],5+int(pair['accepted']))
                    for k in ('wide','narrow'):
                        self.assertIn(name+'/sweep/01_park_'+k+'.npz',physical)
                    if pair['passed']:
                        self.assertTrue(pair['matched'] and pair['accepted'])
                        self.assertEqual((pair['wide'],pair['narrow'],pair['prefix']),('BELOW_CERT','BELOW',3))
                        self.assertLessEqual(max(*pair['acquisition_ms'],pair['processing_ms']),200.)
                        self.assertLessEqual(pair['interval_mm'][0],3.)
                        self.assertGreaterEqual(pair['interval_mm'][1],3.)
                self.assertTrue(g['opening']['accepted'] and g['arrival']['accepted'])
                self.assertEqual(g['arrival']['stamp'],evidence['events'][0]['t'])
                self.assertAlmostEqual(evidence['stamp']-g['arrival']['stamp'],.40)
                self.assertEqual(len(evidence['events']),1)
                for arm in ('psm1','psm3'):
                    grip = g['support'][arm]
                    self.assertGreaterEqual(grip['retained'],3)
                    self.assertGreaterEqual(grip['deepest_mm'],2.5)
                    self.assertGreaterEqual(grip['min_deep_nodes'],2)
                if evidence['passed']:
                    self.assertTrue(g['stroke']['actual']['exact_three'])
                    self.assertEqual(evidence['lost'],[[11,12],[11,36],[35,36],[35,60],[59,60],[59,84]])
                    self.assertEqual(evidence['lost'],g['stroke']['actual']['lost'])
                    self.assertEqual(evidence['native_cut']+evidence['seam'],6)
                    self.assertEqual(evidence['unexpected'],[])
                    self.assertLessEqual(evidence['front_mm'],.40)
                    self.assertLess(g['arrival']['tip_mm'],.05)
                    self.assertLess(g['arrival']['decision']['change_mm'],.05)
            else:
                self.assertLessEqual(g['support']['steps'],195)
        damaged = deepcopy(scores)
        damaged[live.SLOTS[-1]]['second'] = None
        self.assertFalse(grade.summarize(damaged)['review_passed'])
        damaged[live.SLOTS[-1]]['bite'] = None
        self.assertFalse(grade.summarize(damaged)['bite_passed'])
        damaged.pop(live.SLOTS[-1])
        with self.assertRaises(ValueError):
            grade.summarize(damaged)


if __name__=='__main__':
    unittest.main()
