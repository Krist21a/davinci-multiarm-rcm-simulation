"""Verify the crossed controls and the strictly causal, non-actuating history witness."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_return_memory_score as score
from phase4_return_memory_score import run,eye,read,sha,study,live,ROOT,HOME,SLOTS


def support(mm=.01):
    return {k:dict(action='in_band',mm=mm,mad=.002,rows=[4,5,6]) for k in eye.LOCAL}


def sample(i,pair):
    return dict(images=['loaded','hd','wide','hd'+str(i),'wide'+str(i)],tick=i,sides=pair,
                frozen='quiet',local=support())


class ReturnMemory(unittest.TestCase):
    def test_registered_crossover(self):
        first,second = (run.orders(k) for k in run.IDS)
        self.assertEqual(len(first),len(second))
        self.assertEqual(len(first),4)
        self.assertEqual(sha(run.SPEC),run.PIN)
        for i in (0,1,2,3):
            sequences = {first[i],second[i]}
            self.assertEqual(sequences,{(0,)*12+(2,2),run.ORIGINAL[1]})
        for name,orders in zip(run.IDS,[first,second],strict=True):
            exp = study.review.evaluation(name)
            self.assertEqual(exp.ID,name)
            self.assertIs(exp.parent,run.parent.parent)
            self.assertIs(exp.parent_run,run.parent)
            with patch.object(live,'ORDERS',orders):
                for order in orders:
                    steps = list(live.trajectory(order))
                    self.assertEqual(len(steps),14)
                    self.assertEqual(steps[-2:],[(1,[0.,-.00005]),(1,[0.,-.0001])])
                    self.assertTrue(all(y[0]==0. and abs(y[1])<=.00025 for i,y in steps))
                    self.assertLessEqual(sum(abs(k)==2 for k in order),12)
                with self.assertRaises(ValueError):
                    list(live.trajectory([2]*14))
        self.assertEqual(live.ORDERS,run.ORIGINAL)
        with self.assertRaises(ValueError):
            run.orders('unknown')

    def test_motion_cannot_create_an_action_or_call_a_reversal_normal(self):
        end = [0.,.1]
        a,b = [[0.,0.],end],[[0.,-.25],[0.,-.1],end]
        qa,qb = [eye.observe(s,support(),'quiet') for s in (a,b)]
        self.assertEqual(qa['sides'],qb['sides'])
        self.assertEqual(qb['flags'],['none','outward'])
        self.assertFalse(qa['authority'] or qb['authority'])
        self.assertTrue(qa['tests']['outward'] and qb['tests']['current'])
        self.assertFalse(qb['tests']['outward'] or qb['tests']['intersection'])
        self.assertEqual(qb['labels']['outward'],'unresolved')
        for label in ('outward','unresolved','inward'):
            self.assertFalse(eye.observe(a,support(),label)['tests']['intersection'])
        self.assertEqual(eye.observe([[0.,-.25],[0.,.16]],support(),'inward')['labels']['both'],'inward')
        back = eye.observe([[1.5,1.5],[.3,.3],[0.,0.]],support(),'quiet')
        self.assertTrue(back['tests']['outward'])
        self.assertFalse(back['tests']['both'])
        self.assertFalse(eye.observe([[.15,-.15]],support(),'quiet')['tests']['outward'])
        self.assertFalse(eye.observe([[.075,.075]],support(),'quiet')['tests']['outward'])
        self.assertEqual(eye.prior_excursion([[0.,-.12],[0.,0.]]),['none','none'])

    def test_missing_history_and_missing_current_stay_unknown(self):
        v = eye.observe([[None,-.03],[0.,0.]],support(),'quiet')
        self.assertEqual(v['labels']['outward'],'unresolved')
        self.assertFalse(v['tests']['outward'])
        for seq in ([[0.,None]],[[None,0.]],[[None,None]]):
            result = eye.observe(seq,support(),'quiet')
            self.assertFalse(any(t for k,t in result['tests'].items() if k!='local'))
        for seq in ([],[[0.]],[[0.,float('nan')]],[[False,0.]],[[0.,0.,0.]]):
            with self.assertRaises(ValueError):
                eye.observe(seq,support(),'quiet')
        for bad in ('dispersion','overstretch_veto','missing','would_pull'):
            m = support()
            m[eye.LOCAL[1]]['action'] = bad
            self.assertFalse(any(eye.observe([[0.,0.]],m,'quiet')['tests'].values()))
        m = support()
        m[eye.LOCAL[1]]['rows'] = [5,6,7]
        self.assertFalse(eye.local_ok(m))

    def test_future_images_and_stale_views(self):
        seq = [sample(j,[0.,v]) for j,v in enumerate([0.,-.2,-.08,.1])]
        observed = study.evaluate(seq)
        for i in range(1,len(seq)+1):
            self.assertEqual(study.evaluate(seq[:i]),observed[:i])
        bad = deepcopy(seq)
        bad[2]['images'][4] = bad[1]['images'][4]
        with self.assertRaises(ValueError):
            study.evaluate(bad)
        bad = deepcopy(seq)
        bad[-1]['images'][0] = 'other'
        with self.assertRaises(ValueError):
            study.evaluate(bad)
        with self.assertRaises(ValueError):
            study.evaluate(seq[::-1])

    def test_optical_lip_method_accounts_for_direction_and_disagreement(self):
        d = dict(levels=[0,1,2],scatter_mm=[0.,0.,.01],left_mm=.1,right_mm=-.03,opening_mm=-.13)
        e = eye.edge(d,[.08,.1])
        np.testing.assert_allclose(e['relative'],[.02,-.07])
        self.assertEqual(e['narrow_mm'],.13)
        for bad in (dict(levels=[0,1]),dict(right_mm=None),dict(scatter_mm=[.16,0.,0.])):
            self.assertIsNone(eye.edge(dict(d,**bad),[0.,0.])['narrow_mm'])


    def test_refusal_explains_evidence_without_retrying(self):
        diag = score.refusal
        def reading(v):
            if v is None:
                return dict(usable=False,action='missing',e_out_mm=None,MAD_out_mm=None,rows=[])
            action = 'would_pull' if v>.12 else 'overstretch_veto' if v<-.12 else 'in_band'
            return dict(usable=True,action=action,e_out_mm=v,MAD_out_mm=.02,rows=[4,5,7])
        def event(value):
            return dict(reply=dict(current=dict(measurement=reading(value))))
        ev = event(None)
        self.assertEqual(diag.describe(ev)['cause'],'missing_only')
        ev['reply']['current'].update(baseline=dict(measurement=reading(.06)),
            transverse=dict(result=dict(guarded=reading(.26))))
        v = diag.describe(ev)
        self.assertFalse(v['authority'])
        self.assertEqual(v['cause'],'transverse_conflict')
        ev['reply']['current']['measurement'] = reading(-.122)
        self.assertEqual(diag.describe(ev)['cause'],'overstretch_veto')
        ev = event(None)
        ev['supplement'] = dict(independent=reading(.23),cross=reading(None),
            spans=dict(initial=dict(measurement=reading(-.02))))
        self.assertEqual(diag.describe(ev)['cause'],'surface_conflict')
        ev['supplement']['independent'] = reading(-.14)
        self.assertEqual(diag.describe(ev)['cause'],'branch_overstretch')
        for value in [dict(action='pending'),dict(e_out_mm=float('nan')),dict(usable=False),
                      dict(MAD_out_mm=-1.),dict(rows=[4,5,5]),dict(action='missing'),dict(e_out_mm=.22)]:
            with self.assertRaises(ValueError):
                diag.branch(dict(reading(.12),**value))

    def test_isolation_preserves_original_controls(self):
        replica = score.isolated
        root = replica.Folders()
        self.assertEqual(root/replica.B,replica.ROOT/replica.B)
        self.assertEqual(root/replica.A,replica.ROOT/replica.A)
        self.assertEqual(root/(replica.B+'_stage'),replica.ROOT/(replica.B+'_stage'))
        self.assertEqual(root/study.LARGE,study.DATA/study.LARGE)
        self.assertNotEqual(root/replica.A,study.DATA/replica.A)
        with self.assertRaises(ValueError):
            replica.worker(replica.A,24780,[])
        for g in run.IDS:
            with patch.object(run,'DATA',root):
                exp = study.review.evaluation(g)
                self.assertEqual(exp.OUT,replica.ROOT/g)
                self.assertEqual(exp.REPORT,replica.ROOT/g/'audit')
                self.assertEqual(exp.LUA,replica.ROOT/g/'combined.lua')
        self.assertEqual(live.ORDERS,run.ORIGINAL)

    def test_first_attempts_stay_counted(self):
        p = HOME/score.isolated.ID
        self.assertEqual(sha(p/'start.json'),'1970d30db79a28c844fef1029c967404a5b711f9e68b0b251d1afcd9de123d0c')
        cfg = read(p/'start.json')
        self.assertEqual(cfg['script'],sha(Path(score.isolated.__file__)))
        self.assertEqual(cfg['protocol'],run.PIN)
        self.assertFalse(cfg['authority'] or cfg['qualification'])
        self.assertEqual(cfg['history'],'38a7942fc30c2c2d509af87be3f6cde40d5881ce83e6148398e3b4cc1dcd41c7')
        for g,expected in zip(run.IDS,[4,3],strict=True):
            first = cfg['original'][g]
            q = HOME/g
            for name,receipt in [('registration','registration'),('lock','physical'),('outcomes','outcomes')]:
                self.assertEqual(sha(q/(name+'.json')),first[receipt])
            self.assertEqual(read(q/'outcomes.json'),{k:r['outcome'] for k,r in first['cases'].items()})
            self.assertEqual(sum(x['closures']==2 for x in first['cases'].values()),expected)
        for file,digest in cfg['partial_replay'].items():
            self.assertEqual(sha(HOME/run.IDS[0]/file),digest)
        first = cfg['original'][run.IDS[1]]['cases'][SLOTS[0]]
        self.assertEqual((first['outcome'],first['closures']),('rejected',1))
        timed = first['readings']['second']
        self.assertFalse(timed['accepted'])
        self.assertGreater(timed['observer_wall_ms'],200.)
        self.assertEqual((timed['action'],timed['raw_action'],timed['certificate']),
                         ('timeout','BELOW_CERT','BELOW_CERT'))
        install = read(p/(run.IDS[1]+'_install')/'check.json')
        self.assertEqual(install['start'],cfg['original'][run.IDS[1]]['registration'])
        self.assertTrue(install['exited'])

    def test_independent_seals_and_complete_denominators(self):
        archive = HOME/study.ID
        p = HOME/score.isolated.ID
        cfg = read(p/'start.json')
        head = read(archive/'summary.json')
        self.assertEqual(sha(archive/'summary.json'),'e035240f7b12fe10068e276544f28804ce232334b52f62999f28e48ad2699d1c')
        self.assertEqual(head['history_pin'],sha(archive/'lock.json'))
        self.assertEqual(head['replication'],sha(p/'start.json'))
        self.assertEqual(head['diagnostic'],sha(Path(score.refusal.__file__)))
        self.assertEqual(head['scorer'],sha(Path(score.__file__)))
        self.assertEqual(head['lock'],sha(archive/'paired/lock.json'))
        self.assertEqual(head['scores'],sha(archive/'scores.json'))
        self.assertEqual((head['matched'],head['recognized'],head['differing']),(4,8,4))
        self.assertEqual((head['starts'],head['unseen_endpoints']['n']),(3,7))
        self.assertEqual(head['endpoints']['tests']['outward'],dict(true=1,false=0,missed=3))
        self.assertEqual(head['endpoints']['width']['frozen']['unknown'],8)
        self.assertEqual(head['unseen_endpoints']['tests']['outward'],head['unseen_endpoints']['tests']['current'])
        visits = [v for x in head['attempts']['matched_reads'].values() for v in x['visits'].values()]
        self.assertEqual(len(visits),11)
        self.assertTrue(all(v['pixels'] and v['optical'] for v in visits))
        self.assertEqual(head['refusals']['counts'],
                         dict(overstretch_veto=4,surface_conflict=2,transverse_conflict=1))
        self.assertEqual(len(head['refusals']['reproductions']),4)
        for k,pin in head['refusals']['parents'].items():
            self.assertEqual(pin,sha(HOME/k/'recovery/summary.json'))
        for k,group in enumerate(run.IDS):
            folder = p/group
            start = read(folder/'field/start.json')
            field = read(folder/'field/summary.json')
            self.assertEqual(sha(folder/'registration.json'),cfg['original'][group]['registration'])
            self.assertEqual(sha(folder/'lock.json'),field['physical'])
            self.assertEqual(sha(folder/'field/summary.json'),head['parents'][k])
            self.assertEqual(sha(folder/'field/scores.json'),field['scores'])
            self.assertEqual(sha(folder/'field/lock.json'),field['lock'])
            self.assertEqual(start['adapter'],sha(Path(study.review.__file__)))
            self.assertEqual(start['orders'],[list(x) for x in run.orders(group)])
            self.assertEqual(field['verified'],4)
            self.assertTrue(field['reproduced'])
            self.assertEqual(read(archive/'paired/start.json')['sources'][group],
                             dict(images=field['lock'],physical=field['physical']))
            for rel in ('audit','continuation','chain','field'):
                self.assertEqual(sha(folder/rel/'start.json'),read(folder/rel/'lock.json')['start'])
        for folder in (archive,archive/'paired'):
            self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
        for name,digest in read(archive/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/name),digest)
        self.assertFalse(head['authority'] or head['qualification'] or head['independent_trials']
                         or head['autonomous_completions'])
        self.assertEqual([head[k]['n'] for k in ('history','large','paired','endpoints')],[104,23,32,8])
        self.assertEqual([head[k] for k in ('steps','verified_bites','transactions')],[3064,16,112])
        self.assertGreaterEqual(head['min_second_mm'],2.5)
        self.assertLess(head['max_slip_mm'],.15)
        data = read(archive/'scores.json')
        for k,v in score.summarize(**data).items():
            self.assertEqual(head[k],v,k)
        g,n = run.IDS[0],SLOTS[0]
        for key,value in [('deep',2.49),('drift',.151),('before','unpaired'),('events',13)]:
            tamper = deepcopy(data['proof'])
            tamper[g][n][key] = value
            with self.assertRaises(ValueError):
                score.paired(data['rows'],tamper)
        for key,value in [('tick',357),('authority',True),('flags',['wrong','side'])]:
            tamper = deepcopy(data)
            tamper['rows'][g][n][0][key] = value
            with self.assertRaises(ValueError):
                score.summarize(**tamper)

    def test_stage_conflict_cannot_clear_an_alarm(self):
        import phase4_stage_conflict as review
        for reason in ('missing_only','dispersion','overstretch_veto','branch_overstretch',
                       'transverse_conflict','unresolved','previous_alarm'):
            self.assertFalse(review.propose(False,reason,True))
        self.assertTrue(review.propose(False,'surface_conflict',True))
        self.assertFalse(review.propose(True,'surface_conflict',True))
        self.assertFalse(review.propose(False,'surface_conflict',False))
        with self.assertRaises(ValueError):
            review.propose(None,'surface_conflict',True)

    def test_stage_conflict_reproduces_both_workers_and_their_limits(self):
        import phase4_stage_conflict_score as cross
        study = cross.study
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'f07ecdcd5e7f77d2b12c73b5471fde7ca470b590e2d17777fcda7df3d092e2a1')
        self.assertEqual(sha(HOME/study.first.ID/'start.json'),study.PRECHECK)
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(read(p/'start.json')['prior'],study.PRECHECK)
        for path in (p,HOME/study.first.ID):
            for key,digest in read(path/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/key),digest)
        details = read(p/'scores.json')
        summary = read(p/'summary.json')
        self.assertEqual(summary,dict(cross.summarize(details),lock=sha(p/'lock.json'),
                         scores=sha(p/'scores.json'),scorer=sha(Path(cross.__file__))))
        self.assertEqual(summary['readings'],28)
        self.assertEqual(summary['actual_replayed'],6)
        self.assertEqual(summary['changed'],0)
        self.assertEqual(summary['negative_controls'],80)
        self.assertEqual(summary['refusals']['unique_states'],1)
        self.assertEqual(summary['refusals']['methods']['calibrated']['recheck']['history']['normal'],2)
        test = summary['challenges']
        self.assertEqual(test['secondary']['history'],dict(normal=3,abnormal=0,missed=1))
        for v in test['methods'].values():
            self.assertEqual(v['accepted'],dict(normal=4,abnormal=4,missed=0))
            self.assertEqual(v['conflicts'],0)
        for path in ('authority','recheck','ids','negatives'):
            item = deepcopy(details)
            row = item[study.LARGE][SLOTS[-1]][0]
            if path=='authority':
                row['alternate'][path] = True
            elif path=='recheck':
                row[path]['history'] = False
            elif path=='ids':
                row[path].reverse()
            else:
                row[path] = 0
            with self.assertRaises(ValueError):
                cross.summarize(item)
