"""A shaft may return while the grip is unseen. Keep movement and grip evidence separate."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_side_return_v1 as exp
from run_phase4_side_return_v1 import read,sha,HOME,live
import phase4_side_return_audit as audit
from phase4_side_return_audit import eye,reader
import phase4_return_contrast as contrast


IDS = [str(i)*64 for i in range(5)]


def simulate(side=0,positions=(0.,0.,1.,.5,0.),opposite=(0.,)*5,scale=(.238,.247)):
    """Normalized optical trajectories. The two features can disagree on absolute scale."""
    def reading(amount):
        result = {}
        for method,s in zip(eye.METHODS[:-1],scale,strict=True):
            v = amount*s if amount is not None else None
            result[method] = dict(mm=v,state=eye.direction(v))
        a,b = [r['state'] for r in result.values()]
        return dict(result,agreement=dict(state=a if a==b else reader.UNKNOWN))
    pairs = []
    for i,j in reader.PAIRS:
        if j>=len(positions):
            continue
        values = {}
        for k,name in enumerate(eye.SIDES):
            p = positions if k==side else opposite
            values[name] = reading(p[j]-p[i] if None not in (p[j],p[i]) else None)
        pairs.append(dict(i=i,j=j,result=values))
    return pairs


class SideReturn(unittest.TestCase):
    def test_only_one_side_and_no_overshoot(self):
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertNotIn('seed_base',cfg)
        self.assertEqual(cfg['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(cfg['proof'],sha(HOME/exp.proof.ID/'summary.json'))
        self.assertEqual(cfg['ticks'],[353,354,366,372,378])
        self.assertEqual(exp.previous.live.script(),live.script())
        for order in live.ORDERS:
            motion = list(live.trajectory(order))
            self.assertEqual([i for i,_ in motion],[order[0]]*12)
            values = np.array([v for _,v in motion])
            np.testing.assert_array_equal(values[:,order[1]],0.)
            np.testing.assert_allclose(values[:,order[0]],live.STEP*np.array([1,2,3,4,5,6,5,4,3,2,1,0]))
            self.assertTrue(np.all(values<=0.))
        with self.assertRaises(ValueError):
            list(live.trajectory((0,0)))

    def test_relative_motion_is_separate_from_direction(self):
        for i,side in enumerate(eye.SIDES):
            for n,state in enumerate(audit.STATES,3):
                seq = simulate(i,positions=(0.,0.,1.,.5,0.)[:n])
                out = reader.classify(IDS[:n],seq)
                self.assertEqual((out['state'],out['side']),(state,side))
                np.testing.assert_allclose(out['progress'],(n-3)/2.)
            self.assertEqual(seq[2]['result'][side]['agreement']['state'],reader.UNKNOWN)
            self.assertEqual(reader.classify(IDS,simulate(i,positions=(0.,0.,1.,1.,1.)))['state'],
                             'displaced')

    def test_false_returns_and_nonunique_side(self):
        for side in (0,1):
            for contrary in ((0.,0.,1.,0.,0.),(0.,0.,0.,1.,1.),(0.,0.,0.,None,0.)):
                self.assertEqual(reader.classify(IDS,simulate(side,opposite=contrary))['state'],reader.UNKNOWN)
            for travel in ((0.,0.,None,0.,0.),(0.,0.,-1.,0.,0.),(0.,0.,1.,.5,None),
                           (0.,0.,1.,.5,-.5),(0.,0.,0.,0.,0.),(0.,1.,1.,.5,0.)):
                self.assertEqual(reader.classify(IDS,simulate(side,positions=travel))['state'],reader.UNKNOWN)
        pairs = simulate()
        pairs[-1]['result']['left']['texture']['mm'] = -.14
        self.assertEqual(reader.classify(IDS,pairs)['state'],reader.UNKNOWN)
        self.assertEqual(reader.classify(IDS,simulate(scale=(.11,.14)))['state'],reader.UNKNOWN)

    def test_repetition_future_and_missing_pairs(self):
        seq = simulate()
        for ids,pairs in ((IDS[:4]+[IDS[3]],seq),(IDS[:4],seq),(IDS,seq[:-1]),(IDS,seq[::-1])):
            with self.assertRaises(ValueError):
                reader.classify(ids,pairs)
        prefix = [p for p in seq if p['j']<3]
        first = reader.classify(IDS[:3],prefix)
        logs = [dict(tick=366,anchor='u',digests=IDS[:3],process_ms=500.,assessments=[first])]
        expected,agree = audit.compare_prefixes(logs,IDS[:3],prefix,'u',False)
        self.assertEqual((expected,agree),([first],[True]))
        logs[0]['assessments'] = [dict(first,state='returned')]
        self.assertEqual(audit.compare_prefixes(logs,IDS[:3],prefix,'u',False)[1],[False])
        logs[0]['digests'] = IDS[:4]
        with self.assertRaises(ValueError):
            audit.compare_prefixes(logs,IDS[:3],prefix,'u',False)
        with self.assertRaises(ValueError):
            audit.compare_prefixes([],IDS,seq,'u',True)

    def test_independent_two_cut_replay(self):
        p = HOME/exp.ID
        batch,files = read(p/'registration.json'),read(p/'lock.json')
        self.assertEqual(sha(p/'lock.json'),'31ff66cc0ea624bba58daae1100520ddb275681a9050bad82c7d7d5ff307d809')
        self.assertEqual(sha(p/'field/lock.json'),'51db84b6b2b8d7ed5373b4e022a951d29c6579677df3ba7b98dd9ae6c195717c')
        self.assertEqual(sha(p/'field/summary.json'),'b83e140e890fdd8e5af149d8d1d46ce2daad1d3d0ddd73e232bac716d86f9c69')
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        self.assertEqual(files['registration.json'],sha(p/'registration.json'))
        self.assertEqual(files['outcomes.json'],sha(p/'outcomes.json'))
        for module in (exp,live,live.prior,live.drive,eye,reader,reader.original):
            path = Path(module.__file__)
            self.assertEqual(batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()],sha(path))
        for part in ('audit','continuation','chain','field'):
            self.assertEqual(read(p/part/'lock.json')['start'],sha(p/part/'start.json'))
        cfg = read(p/'field/start.json')
        for key,module in (('worker',reader),('scorer',audit),('eye',eye),('support_trace',audit.support)):
            self.assertEqual(cfg[key],sha(Path(module.__file__)))
        self.assertEqual(cfg['physical'],sha(p/'lock.json'))
        self.assertEqual(cfg['pairs'],[list(v) for v in reader.PAIRS])
        rows = read(p/'field/scores.json')
        s = audit.summarize(rows,batch)
        self.assertEqual(read(p/'field/summary.json'),dict(s,lock=sha(p/'field/lock.json'),
            physical=sha(p/'lock.json'),scores=sha(p/'field/scores.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertFalse(s['active_recovery'] or s['complete_cuts'] or s['authority'] or s['qualification'])
        self.assertEqual(s['closures'],[2,2,2,2])
        self.assertEqual((s['observations'],s['off_axis'],s['right_possible']),(20,0,0))
        self.assertEqual((s['comparisons'],s['negative_checks']),(28,56))
        for i,r in enumerate(rows.values()):
            self.assertTrue(r['damage']['exact'] and r['support']['safe'])
            self.assertEqual(r['support']['steps'],379)
            self.assertEqual(r['damage']['lost'],10)
            self.assertEqual(r['field']['motion']['order'],list(live.ORDERS[i]))
            self.assertEqual([v['tick'] for v in r['field']['shots']],list(live.TICKS))
            self.assertEqual(r['field']['prefix'],dict(images=29,identical=29,physical=True,matched=True))
            self.assertEqual(len(r['field']['material']),5)
            self.assertEqual(len(r['field']['passive']),3)
            self.assertEqual(len(r['field']['ids']),5)
        self.assertEqual((s['matched'],s['verified']),(4,4))
        self.assertEqual(s['causal']['replayed'],12)
        self.assertEqual(s['causal']['states'],{"displaced":4,"partial":2,"returned":4})
        self.assertEqual(s['causal']['false_returns'],0)
        self.assertEqual({m:v['joint'] for m,v in s['methods'].items()},{"outline":16,"texture":22,"agreement":16})
        item = rows[exp.SLOTS[0]]['field']
        old = item['passive'][1]['digests']
        item['passive'][1]['digests'] = item['ids']
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)
        item['passive'][1]['digests'] = old
        first = rows[exp.SLOTS[0]]['field']['pairs'][1]
        first['tcp_mm'].reverse()
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)
        first['tcp_mm'].reverse()
        first['result']['left']['agreement']['state'] = 'unsupported'
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)

    def test_paired_alternative_and_aperture(self):
        p = HOME/contrast.ID
        self.assertEqual(sha(p/'summary.json'),'cf3c7713b86ff06edba1d9bbb83b1219bdf958ae0f0499185aa152502fb53c19')
        self.assertEqual(read(p/'start.json'),contrast.plan())
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(sha(p/'start.json'),'9a1dd5cb2048a3bb5b73fa09039423b9625d71caa973fbc2d748bb3155c0ea14')
        rows = read(p/'scores.json')
        s = contrast.summarize(rows)
        parent = HOME/exp.ID
        self.assertEqual(read(p/'summary.json'),dict(s,parent=sha(parent/'field/summary.json'),
             physical=[sha(HOME/m.ID/'lock.json') for m in (exp.previous,exp)],
             lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        self.assertEqual([s['initial'],s['rejected'],s['false_partial'],s['false_return']],[4,8,0,0])
        self.assertEqual(s['overall']['n'],28)
        self.assertEqual([s['overall']['sides'],s['overall']['gap']['correct'],
                          s['overall']['outer']['correct']],[21,18,18])
        examples = rows[exp.SLOTS[0]]
        examples['labels'][2] = dict(side='left',state='returned',progress=[1.]*4)
        self.assertFalse(contrast.summarize(rows)['negative_passed'])
        examples['reading'][1]['expected'].reverse()
        with self.assertRaises(ValueError):
            contrast.summarize(rows)

    def test_matched_material_paths(self):
        import phase4_return_hysteresis as ins
        p = HOME/ins.ID
        self.assertEqual(sha(p/'summary.json'),'22419ccf69a97415746666d52470911023b5c92c8798b24b2e196ac9530f30ec')
        self.assertEqual(read(p/'start.json'),ins.plan())
        self.assertEqual(sha(p/'start.json'),'a4b44e6f9f41ca776d56be089fe5ca16f00fe0b222c4c4f0582acfd4c7a99d6d')
        rows = read(p/'scores.json')
        s = ins.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,protocol=sha(p/'start.json'),
             parent=sha(HOME/exp.ID/'field/summary.json'),scores=sha(p/'scores.json')))
        self.assertEqual([s[k]['count'] for k in ('paired','home','held')],[24,4,4])
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        rows[exp.SLOTS[1]][1]['arms']['psm3']['position_mm'] = .021
        with self.assertRaises(ValueError):
            ins.summarize(rows)


    def test_fraction_degeneracy_and_no_direction_overrides(self):
        import phase4_return_fraction as method
        home = np.array([2.,1.,0.])
        peak = np.array([0.,1.,2.])
        self.assertIsNone(method.coordinate(home,home,home))
        self.assertEqual(method.coordinate(home,peak,(home+peak)*.5),.5)
        self.assertEqual(method.appearance([None]*3),[None,None])
        for values in ([None,.4],[np.nan,.5],[.25,.5],[.5,.75]):
            self.assertEqual(method.label(values,dict(agreement=dict(state='quiet')),
                                          dict(agreement=dict(state='quiet'))),reader.UNKNOWN)
        a = dict(agreement=dict(state='quiet'))
        b = dict(agreement=dict(state='inward'))
        self.assertEqual(method.label([1.,1.],a,b),reader.UNKNOWN)
        for k in eye.METHODS[:-1]:
            a[k] = b[k] = dict(mm=0.)
        self.assertEqual(method.distances(a,b),[None,None])

    def test_posthoc_replay_keeps_negative_and_omitted_frame_controls(self):
        import phase4_return_fraction_screen as study
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'784f7b5c56fdc6b274e3fe44b0f53050b75d47bd776cbbe3079a84db99dc2f76')
        spec = read(p/'start.json')
        self.assertEqual(spec['source'],sha(HOME/exp.ID/'field/summary.json'))
        self.assertEqual(spec['control'],sha(HOME/contrast.ID/'summary.json'))
        self.assertEqual(spec['sequences'],[list(seq) for seq in study.SEQUENCES])
        for path,digest in spec['inputs'].items():
            self.assertEqual(sha(exp.ROOT/path),digest)
        self.assertEqual(sha(p/'start.json'),'27eb3c6713e9742d97d14423b63941bc15a20fa0eab0b65651c1169368a2d077')
        self.assertEqual(sha(p/'lock.json'),'3068c181102b3910688c0ba9d1d14c00165c30d18a4cc4141b7423946a3a9b1a')
        rows = read(p/'scores.json')
        s = study.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertTrue(s['post_hoc'])
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        self.assertEqual(s['methods']['original']['partial'],2)
        for key in study.observer.METHODS:
            self.assertEqual(s['methods'][key],dict(partial=4,returned=4,rejected=8,invariant=8,
                                                    premature=0,retain_for_testing=True))
        rows[exp.previous.ID][exp.SLOTS[1]]['rows'][2]['labels']['appearance'] = 'returned'
        self.assertFalse(study.summarize(rows)['methods']['appearance']['retain_for_testing'])


if __name__=='__main__':
    unittest.main()
