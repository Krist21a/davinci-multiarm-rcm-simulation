"""Earlier unilateral returns and incomplete returns must be distinguishable without timing labels."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_side_crossover_v1 as exp
from run_phase4_side_crossover_v1 import live,sha,read,HOME,SLOTS
import phase4_side_crossover_audit as audit
import phase4_side_span as span
from phase4_side_crossover_audit import reader,eye
from test_phase4_side_return import IDS,simulate


class Crossover(unittest.TestCase):
    def test_swapped_sides_common_time_and_unrecovered_controls(self):
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(cfg['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(cfg['study'],sha(HOME/exp.study.ID/'summary.json'))
        self.assertNotIn('seed_base',cfg)
        self.assertEqual(live.TICKS,(353,354,366,374,382))
        self.assertEqual(exp.previous.live.script(),live.script())
        for i,(order,old) in enumerate(zip(live.ORDERS,exp.previous.live.ORDERS,strict=True)):
            self.assertNotEqual(order[0],old[0])
            pairs = list(live.trajectory(order))
            self.assertEqual([j for j,v in pairs],[order[0]]*14)
            motion = np.array([v for _,v in pairs])
            np.testing.assert_array_equal(motion[:,1-order[0]],0.)
            mm = -1000.*motion[:,order[0]]
            self.assertTrue(np.all(mm>=0) and np.all(mm<=.300001))
            np.testing.assert_allclose(mm[:6],np.arange(1,7)*.05,atol=1.e-12)
            self.assertTrue(np.all(np.diff(mm[5:])<=0.) and np.all(np.diff(mm[5:])>=-.050001))
            np.testing.assert_allclose(mm[[9,13]],[(.2,0.),(.1,0.),(.3,.15),(.15,.15)][i])
        for order in ((0,2,6),(1,3,3),(1,2,7),(1,2)):
            with self.assertRaises(ValueError):
                list(live.trajectory(order))

    def test_still_other_arm_and_changed_anchor(self):
        prefix = simulate(1,positions=(0.,0.,1.))
        initial = reader.assess(IDS[:3],prefix,[None]*3)
        self.assertEqual(initial['original']['side'],'right')
        self.assertEqual(set(initial['labels'].values()),{'displaced'})
        log = dict(tick=366,anchor='u',digests=IDS[:3],assessments=[initial],process_ms=2.)
        self.assertEqual(audit.compare_prefixes([log],IDS[:3],prefix,'u',[initial],False),[True])
        for key,value in (('tick',374),('anchor','v'),('digests',IDS),('process_ms',float('nan'))):
            with self.assertRaises(ValueError):
                audit.compare_prefixes([dict(log,**{key:value})],IDS[:3],prefix,'u',[initial],False)
        negative = simulate(1,opposite=(0.,0.,0.,1.,1.))
        refused = reader.assess(IDS,negative,[None]*5)
        self.assertIsNone(refused['original']['side'])
        self.assertEqual(set(refused['labels'].values()),{'unresolved'})
        with self.assertRaises(ValueError):
            reader.assess(IDS,negative[:-1],[None]*5)
        with self.assertRaises(ValueError):
            reader.assess(IDS[:-1]+[IDS[0]],negative,[None]*5)

    def test_frozen_distances_and_appearance_have_separate_failures(self):
        empty = [[None,None] for _ in IDS]
        for seq,wanted in (((0.,0.,1.,1.,1.),'displaced'),((0.,0.,1.,1.,.5),'partial'),
                           ((0.,0.,1.,.5,0.),'returned')):
            out = reader.assess(IDS,simulate(0,positions=seq),empty)
            self.assertEqual(out['labels']['distances'],wanted)
            self.assertEqual(out['labels']['appearance'],'unresolved')

    def test_no_credit_for_wrong_arm_premature_return_or_replay_mismatch(self):
        seq = []
        for order in live.ORDERS:
            for i,t in enumerate((0,*order[1:])):
                state = 'returned' if t==6 else 'partial' if t else 'displaced'
                gold = dict(side=eye.SIDES[order[0]],state=state)
                seq.append(('slot',i,gold,dict(original=gold.copy())))
        self.assertTrue(audit.grade(seq,'original',True)['retained'])
        self.assertFalse(audit.grade(seq,'original',False)['retained'])
        seq[-1][-1]['original']['state'] = 'returned'
        seq[2][-1]['original']['side'] = 'left'
        score = audit.grade(seq,'original',True)
        self.assertFalse(score['retained'])
        self.assertEqual(score['false_returns'],2)
        self.assertEqual(score['correct'],10)

    def test_material_action_is_independent(self):
        actual = ['would_pull','dispersion','overstretch_veto','in_band']
        self.assertEqual(span.contingency(actual,[False,True,True,False]),dict(
            n=4,correct_pull=0,false_pull=2,missed_pull=1,correct_no_pull=1))
        with self.assertRaises(ValueError):
            span.contingency(actual,[True])

    def test_live_and_replay_evidence(self):
        p = HOME/exp.ID
        batch,files = read(p/'registration.json'),read(p/'lock.json')
        self.assertEqual(sha(p/'lock.json'),'248df8e3fe51ebbc28ed2a3517308bba35f2bcd801b568c30154d98f6b533861')
        self.assertEqual(sha(p/'field/lock.json'),'06a46d0e8d6dd3c687bed6db0491012f7cd5a5e1584c1dcfb054e8d2d5e582ad')
        self.assertEqual(sha(p/'field/summary.json'),'da014f11fac57002764c0a9ac95305c19df4c91296981ad3c0946c33eaa5536e')
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(files[name],sha(p/name))
        for module in (exp,live,live.prior,eye,reader,reader.progress,reader.baseline):
            path = Path(module.__file__)
            self.assertEqual(batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()],sha(path))
        for part in ('audit','continuation','chain','field'):
            self.assertEqual(read(p/part/'lock.json')['start'],sha(p/part/'start.json'))
        cfg = read(p/'field/start.json')
        for key,module in (('worker',reader),('scorer',audit),('eye',eye),('support_trace',audit.support),
                           ('original',reader.baseline),('progress',reader.progress)):
            self.assertEqual(cfg[key],sha(Path(module.__file__)))
        self.assertEqual(cfg['physical'],sha(p/'lock.json'))
        self.assertEqual(cfg['pairs'],[list(v) for v in reader.PAIRS])
        self.assertEqual(cfg['methods'],list(reader.METHODS))
        rows = read(p/'field/scores.json')
        s = audit.summarize(rows,batch)
        self.assertEqual(read(p/'field/summary.json'),dict(s,lock=sha(p/'field/lock.json'),
            physical=sha(p/'lock.json'),scores=sha(p/'field/scores.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertFalse(s['active_recovery'] or s['complete_cuts'] or s['authority'] or s['qualification'])
        self.assertEqual(s['closures'],[2,2,2,2])
        self.assertEqual((s['observations'],s['off_axis'],s['right_possible']),(20,0,0))
        self.assertEqual((s['comparisons'],s['negative_checks']),(28,56))
        self.assertEqual((s['matched'],s['verified'],s['reproduced']),(4,4,12))
        for i,r in enumerate(rows.values()):
            self.assertTrue(r['damage']['exact'] and r['support']['safe'])
            self.assertEqual(r['support']['steps'],383)
            self.assertEqual(r['damage']['lost'],10)
            self.assertEqual(r['field']['motion']['order'],list(live.ORDERS[i]))
            self.assertEqual(r['field']['motion']['verified'],14)
            self.assertEqual([v['tick'] for v in r['field']['shots']],list(live.TICKS))
            self.assertEqual(r['field']['prefix'],dict(images=28,identical=28,physical=True,matched=True))
            self.assertEqual(len(r['field']['material']),5)
            self.assertEqual(len(r['field']['passive']),3)
            self.assertEqual(len(r['field']['ids']),5)
            self.assertEqual(r['field']['actual'][-1]['state'],'returned' if i<2 else 'partial')
        self.assertEqual([v['correct'] for v in s['causal'].values()],[8,11,12])
        self.assertEqual([v['false_returns'] for v in s['causal'].values()],[1,1,0])
        item = rows[SLOTS[0]]['field']
        item['pairs'][1]['tcp_mm'].reverse()
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)
        item['pairs'][1]['tcp_mm'].reverse()
        held = item['motion']['holds']
        item['motion']['holds'] = []
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)
        item['motion']['holds'] = held
        item = rows[SLOTS[2]]['field']
        item['actual'][-1]['state'] = 'returned'
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)

    def test_isolated_span_assessment(self):
        p = HOME/span.ID
        self.assertEqual(sha(p/'summary.json'),'2eadb3e96f192ba3695055f2bc176ca3ebf189b952e916b482e332121cab85a8')
        self.assertEqual(sha(p/'start.json'),'91370293c9ed10605f23cb2147f09b27802e89f0d143db0f465af6fe2ffc5091')
        self.assertEqual(read(p/'start.json'),span.plan())
        rows = read(p/'scores.json')
        s = span.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,protocol=sha(p/'start.json'),
            parents={m.ID:sha(HOME/m.ID/'field/summary.json') for m in span.MODULES},
            scores=sha(p/'scores.json')))
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        self.assertEqual([s[k]['n'] for k in ('overall','completed','incomplete')],[32,6,2])
        self.assertEqual([s['peak'][side]['n'] for side in eye.SIDES],[4,4])
        for m in reader.METHODS:
            self.assertEqual(s['naive'][m]['direct']['n'],12)
        rows[exp.ID][SLOTS[0]][1]['whole'] = 'changed'
        with self.assertRaises(ValueError):
            span.summarize(rows)


if __name__=='__main__':
    unittest.main()
