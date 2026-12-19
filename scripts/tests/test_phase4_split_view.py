"""Causal masking, independent direction, and non-actuating support requests."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_split_view_v1 as exp
from run_phase4_split_view_v1 import HOME,SLOTS,read,sha,live
import phase4_split_view_audit as audit
from phase4_split_view import fusion


def observations():
    def ids(i):
        return f'{i:064x}'
    def pair(i,j,x,y):
        result = {side:dict(texture=dict(mm=v)) for side,v in zip(fusion.SIDES,(x,y),strict=True)}
        return dict(i=i,j=j,result=result)
    w = dict(images=[dict(digest=ids(i)) for i in range(5)],pairs=[
        pair(0,1,0.,0.),pair(1,2,.06,0.),pair(2,3,0.,.2),pair(1,3,.05,.2),
        pair(3,4,-.06,0.),pair(1,4,0.,.2),pair(2,4,-.08,.2)])
    h = [dict(digest=ids(i+10),jaw=x,action='would_pull') for i,x in enumerate((.02,.18,.18,.02,.02))]
    return w,h,['in_band','would_pull','missing','overstretch_veto','missing']


class SplitView(unittest.TestCase):
    def test_no_later_image_or_silent_reuse(self):
        w,h,a = observations()
        rows = audit.prefixes(w,h,a)
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]['fixed']['split'],['inward','quiet'])
        self.assertEqual(rows[0]['fixed']['wide'],['quiet','quiet'])
        self.assertEqual(rows[1]['fixed']['split'],['inward','inward'])
        self.assertEqual(rows[1]['recent']['split'],['quiet','inward'])
        self.assertEqual(rows[2]['fixed']['split'],['quiet','inward'])
        self.assertEqual(rows[2]['recent']['split'],['outward','quiet'])
        self.assertNotIn(h[-1]['digest'],rows[-1]['hd'])
        self.assertEqual(rows[0]['preview']['corroborated'],['left'])
        self.assertEqual(rows[1]['preview']['candidate'],['left','right'])
        self.assertEqual(rows[1]['preview']['corroborated'],[])
        self.assertEqual(rows[2]['preview']['corroborated'],[])
        h[3]['jaw'] = None
        w['pairs'][4]['result']['right']['texture']['mm'] = 3.
        self.assertEqual(rows[:2],audit.prefixes(w,h,a)[:2])
        self.assertFalse(audit.prefixes(w,h,a)[2]['preview']['candidate'])
        h[2]['digest'] = h[1]['digest']
        with self.assertRaises(ValueError):
            audit.prefixes(w,h,a)

    def test_invalid_pairs_and_vetoes(self):
        w,h,a = observations()
        w['pairs'].pop(3)
        with self.assertRaises(ValueError):
            audit.prefixes(w,h,a)
        for missing in (None,float('nan'),float('inf'),True):
            self.assertIsNone(fusion.delta(missing,0.))
            self.assertIsNone(fusion.delta(0.,missing))
        for states in (['quiet','quiet'],['outward','inward'],['inward','unresolved']):
            d = fusion.suggestion(states,'would_pull','would_pull')
            self.assertFalse(d['candidate'] or d['corroborated'] or d['authority'])
        for label in ('in_band','dispersion','missing','overstretch_veto'):
            self.assertFalse(fusion.suggestion(['quiet','inward'],label,'would_pull')['candidate'])
            self.assertFalse(fusion.suggestion(['quiet','inward'],'would_pull',label)['corroborated'])

    def test_original_actuators_and_mirrored_stimuli(self):
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertIs(live.Trial.change,live.base.Trial.change)
        self.assertEqual(live.script(),live.base.script())
        self.assertEqual(live.HD_TICKS,(354,366,374,382,383))
        self.assertEqual(len(audit.history_with_parent()),55)
        self.assertEqual(read(exp.SPEC)['orders'],[list(t) for t in live.ORDERS])
        old_orders = live.base.ORDERS
        xs = []
        for order in live.ORDERS:
            x = np.array([v for _,v in live.trajectory(order)])
            xs.append(x)
            self.assertEqual(x.shape,(14,2))
            self.assertTrue(np.all((x<=0.)&(x>=-.00030)))
            increments = np.diff(np.vstack((np.zeros(2),x)),axis=0)
            self.assertTrue((np.count_nonzero(increments,axis=1)<=1).all())
            self.assertLessEqual(np.max(abs(increments)),.00005+1.e-15)
        self.assertIs(live.base.ORDERS,old_orders)
        np.testing.assert_array_equal(xs[0],xs[3][:,::-1])
        np.testing.assert_array_equal(xs[1],xs[2][:,::-1])
        np.testing.assert_allclose(-1000.*xs[0][[5,9,13]],[[.15,0.],[.15,.2],[0.,.2]])
        np.testing.assert_allclose(-1000.*xs[1][[5,9,13]],[[0.,.25],[0.,.25],[0.,.05]])
        with self.assertRaises(ValueError):
            list(live.trajectory(old_orders[0]))

    def test_reproduce_prior_exploratory_split_from_archived_readings(self):
        rows = read(HOME/exp.parent_run.ID/'field/scores.json')
        samples = []
        for row in rows.values():
            r = row['field']
            wide = dict(images=[dict(digest=d) for d in r['ids']],pairs=r['pairs'])
            hd = [fusion.sample(h['digest'],dict(jaw=b['jaw'],widths=b['methods']))
                  for h,b in zip(r['hd'],r['bank'],strict=True)]
            r['split'] = audit.prefixes(wide,hd,[v['measures']['combined']['action'] for v in r['hd']])
            samples.extend(audit.assess(r))
        self.assertEqual(audit.direction_score(samples,'fixed','split','tcp')['joint'],12)
        self.assertEqual(audit.direction_score(samples,'fixed','wide','tcp')['joint'],8)
        r['split'][1]['recent']['split'][0] = 'invented'
        with self.assertRaises(ValueError):
            audit.assess(r)

    def test_source_locks_archived_replay_and_joint_scores(self):
        p = HOME/exp.ID
        self.assertEqual(sha(p/'lock.json'),'aed3a2f36dbe52c3646ba4d9c5d274cc3bb1e5e23b966cb522ac90c3fff0aeb5')
        self.assertEqual(sha(p/'field/lock.json'),'89e0a2f3ecf849cfee40ccc3127106561172596e7d4df935536061cecdc53f47')
        self.assertEqual(sha(p/'field/summary.json'),'b77b1acdfc2e33e2e6208b1f00b2b8ff46050c500950ad5f1a60b2a20b86bc6b')
        files,batch = read(p/'lock.json'),read(p/'registration.json')
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(files[name],sha(p/name))
        for module in (exp,live,live.fusion,exp.study,audit.base,live.base,live.eye,live.channel):
            path = Path(module.__file__)
            self.assertEqual(batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()],sha(path))
        for part in ('audit','continuation','chain','field'):
            self.assertEqual(read(p/part/'lock.json')['start'],sha(p/part/'start.json'))
        plan = read(p/'field/start.json')
        self.assertEqual(plan['physical'],sha(p/'lock.json'))
        self.assertEqual(plan['chain'],sha(p/'chain/lock.json'))
        self.assertEqual(plan['split'],sha(Path(fusion.__file__)))
        self.assertEqual(plan['analysis'],sha(Path(audit.__file__)))
        self.assertEqual((plan['primary'],plan['width']),(fusion.PRIMARY,fusion.WIDTH))
        rows = read(p/'field/scores.json')
        s = audit.summarize(rows)
        self.assertEqual(read(p/'field/summary.json'),dict(s,lock=sha(p/'field/lock.json'),
            physical=sha(p/'lock.json'),scores=sha(p/'field/scores.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertEqual((s['verified'],s['matched'],s['steps'],s['split_replayed']),(4,4,56,12))
        self.assertEqual((s['wide'],s['hd'],s['bank'],s['negative_checks']),(12,20,20,40))
        self.assertTrue(s['reproduced'])
        self.assertFalse(s['authority'] or s['executed'] or s['qualification'] or s['checks']['both'])
        self.assertEqual(s['estimates']['recent']['tcp']['split']['outward'],4)
        self.assertEqual(s['anchors'],dict(count=4,distinct=3,seen=4))
        self.assertEqual(s['checks'],dict(directions=True,width=False,both=False))
        for label in ('fixed','recent'):
            for ref in ('tcp','outer'):
                m = s['estimates'][label][ref]
                self.assertEqual((m['split']['joint'],m['wide']['joint']),(12,10))
        self.assertEqual(s['estimates']['recent']['tcp']['split']['correct_stationary'],2)
        width = s['unseen']['scores'][fusion.WIDTH]
        self.assertEqual((width['n'],width['pulls'],width['missed'],width['false_pull']),(16,6,0,4))
        self.assertEqual(s['preview']['candidate']['false_arms'],3)
        self.assertEqual(s['preview']['corroborated']['suggested'],0)
        for r in rows.values():
            self.assertEqual((r['closures'],r['damage']['lost']),(2,10))
            self.assertTrue(r['verified'])
        f = rows[SLOTS[0]]['field']
        f['split'][0]['hd'][-1] = f['hd'][-1]['digest']
        with self.assertRaises(ValueError):
            audit.summarize(rows)
        rows = read(p/'field/scores.json')
        rows[SLOTS[1]]['field']['split'][1]['preview']['authority'] = True
        with self.assertRaises(ValueError):
            audit.summarize(rows)


if __name__=='__main__':
    unittest.main()
