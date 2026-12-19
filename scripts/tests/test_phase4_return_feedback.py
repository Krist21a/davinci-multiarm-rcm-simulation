"""Separate optical requests, mechanical vetoes, and true width outcomes."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','tests','learn','build')]
import phase4_return_transfer as transfer
import phase4_return_response as response
import phase4_return_feedback as loop
import phase4_lip_transfer as lip
import phase4_return_reserve as reserve
import phase4_reserve_transfer as cross
import phase4_reserve_crossed as deep
import run_phase4_return_feedback_v2 as v2
import phase4_return_feedback_audit_v2 as pair_audit
import phase4_return_repeat as repeat
import phase4_return_feedback_audit as audit
import run_phase4_return_feedback_v1 as trial
from phase4_return_response import HOME,ROOT,read,sha


class MatchedReturn(unittest.TestCase):
    def verified(self,study,pin):
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),pin)
        cfg = read(p/'start.json')
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        for key,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/key),h,key)
        rows = read(p/'scores.json')
        report = study.summarize(rows,cfg)
        self.assertEqual(read(p/'summary.json'),dict(report,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials'])
        return cfg,rows,report

    def test_aperture_transfer(self):
        cfg,rows,s = self.verified(transfer,response.PIN)
        self.assertEqual((s['attempts'],s['starts'],s['endpoints'],s['uncut'],s['blank']),(8,3,8,0,96))
        self.assertEqual(loop.eye.UPPER,(cfg['upper']['proximal'],cfg['upper']['change']))
        for k in ('proximal','change'):
            t = s['tests'][k]
            self.assertEqual((t['alarms'],t['detected'],t['false'],t['initial_above']),(6,6,0,0))
        self.assertEqual(s['tests']['distal']['detected'],2)
        rows[next(iter(rows))][audit.SLOTS[1]]['views'][transfer.TEST]['values']['change'] = None
        self.assertEqual(transfer.summarize(rows,cfg)['tests']['change']['detected'],5)

    def test_physical_contrast(self):
        cfg,rows,s = self.verified(response,read(trial.SPEC)['response'])
        self.assertEqual((s['profiles'],s['starts']),(80,3))
        for k,expected in zip(response.OUTWARD,([4,4,4,4,0],[0,4,0,2,4],[0,0,4,0,4],[0,0,0,0,4]),strict=True):
            modes = s['tests'][k]['modes']
            self.assertEqual([r['restored'] for r in modes.values()],expected)
            self.assertTrue(all(r['contacts']==4 for r in modes.values()))
        self.assertEqual(s['tests']['hold']['modes']['double']['pull'],4)
        rows[audit.SLOTS[0]]['trials']['left_out']['right']['restored'] = True
        with self.assertRaises(ValueError):
            response.summarize(rows,cfg)

    def test_two_tick_reversals(self):
        start = np.broadcast_to(np.eye(3,4),(2,3,4)).copy()
        start[1,0,3] = .01
        u = np.array([.6,.8,0.])
        for o,out in response.OUTWARD.items():
            for m,back in response.INWARD.items():
                path = response.poses(start,u,o,m)
                np.testing.assert_array_equal(path[::2],path[1::2])
                self.assertTrue((path[:,:,:,:3]==start[:,:,:3]).all())
                offset = (path[:,:,:,3]-start[:,:,3])@u*1.e6*[-1.,1.]
                np.testing.assert_allclose(offset[5],out,atol=1.e-9)
                np.testing.assert_allclose(offset[-1],np.subtract(out,back),atol=1.e-9)
                self.assertLessEqual(np.max(abs(np.diff(offset,axis=0))),25.+1.e-9)
        with self.assertRaises(ValueError):
            response.poses(start,-u,'hold','stay')

    def test_two_channels_and_banks_are_required(self):
        def evidence(i):
            item = dict(direction=i,mm=-.03 if i else 0.)
            return dict(observed=True,center=True,channels={k:item.copy() for k in loop.eye.peaks.FEATURES})
        screen = dict(sides=dict(left=evidence(1),right=evidence(0)))
        inc = dict(opening_mm=.08,scatter_mm=[.01,.01,.02])
        def propose(widths=(1.1,1.39,1.47),delta=.37):
            out = loop.eye.decision(widths,delta,inc,screen)
            self.assertFalse(out['cut'] or out['release'])
            return out['return_sides']
        self.assertEqual(propose(),[True,False])
        self.assertFalse(any(propose((1.1,None,1.47))))
        self.assertFalse(any(propose(delta=None)))
        self.assertFalse(any(propose((1.1,1.37,1.41),.28)))
        screen['sides']['right'] = evidence(-1)
        self.assertEqual(propose(),[True,True])
        screen['sides']['left']['channels']['outline']['direction'] = 0
        self.assertFalse(any(propose()))
        screen['sides']['left'] = evidence(0)
        self.assertEqual(propose(),[False,True])
        inc['scatter_mm'][2] = .09
        self.assertFalse(any(propose()))
        inc['scatter_mm'] = None
        self.assertFalse(any(propose()))

    def test_veto_cannot_select_a_side(self):
        for o in loop.ORDERS:
            travel = loop.distances(o,3)
            for left in (False,True):
                for right in (False,True):
                    proposal = [left,right]
                    expected = 'stay' if not any(proposal) else (
                        'reverse' if proposal==[v>0. for v in travel] else 'veto')
                    self.assertEqual(loop.route(travel,proposal),expected)
        with self.assertRaises(ValueError):
            loop.route([.00015,0.],[True,False])
        with self.assertRaises(ValueError):
            loop.route([0.,0.],[0,1])

    def test_original_online_proposals(self):
        p = HOME/trial.ID
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(sha(p/'fixture/summary.json'),'a4c1f2ddbf3bdfee0c352ee6fd742cb23e97c508f6419facf9bbc3b221ab04cc')
        self.assertEqual(read(p/'registration.json')['binding']['return_feedback'],read(trial.SPEC))
        rows = read(p/'fixture/scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(p/'fixture/summary.json'),dict(report,physical=sha(p/'lock.json'),
                         lock=sha(p/'fixture/lock.json'),scores=sha(p/'fixture/scores.json')))
        self.assertEqual((report['steps'],report['matched_prefix'],report['images']),(1900,1852,176))
        self.assertEqual((report['exact'],report['restored'],report['hold'],report['veto']),(2,1,1,0))
        self.assertFalse(report['fixture_passed'] or report['release'] or report['full_cuts'])
        rows[audit.SLOTS[2]]['action'] = 'reverse'
        with self.assertRaises(ValueError):
            audit.summarize(rows)

    def test_shadow_replay_and_direction_conflict(self):
        cfg,rows,s = self.verified(lip,'2cb97e362a72c24d6c1bd73882f7754e978ed64bec81dc2331e52d1daffb51ff')
        middle = s['tests'][trial.ID+'/middle']
        self.assertEqual(s['negative'],74)
        self.assertEqual([r['exact'] for r in middle.values()],[2,3,3,4])
        self.assertTrue(all(r['dense_new']['wrong']==0 for r in s['tests'].values()))
        self.assertEqual(s['tests'][trial.ID+'/end']['dense_new']['false_gap'],1)
        v = rows[trial.ID][audit.SLOTS[2]]['middle']['grids']['dense']
        x = deepcopy(v)
        self.assertEqual(lip.observer.labels(x['screen'],x['increment']),['still','out'])
        x['increment']['left_mm'] = x['increment']['scatter_mm'][0]+.01
        self.assertEqual(lip.observer.labels(x['screen'],x['increment']),['unknown','out'])
        x = deepcopy(v)
        x['screen']['sides']['left']['center'] = False
        self.assertEqual(lip.observer.labels(x['screen'],x['increment']),['unknown','out'])
        x['increment']['opening_mm'] = None
        self.assertEqual(lip.observer.labels(x['screen'],x['increment']),['unknown','unknown'])

    def test_reserved_travel_at_original_closure(self):
        cfg,rows,s = self.verified(reserve,'40dae9dcd20bfd064ba552238a9d0c181b2c86ee9bb5d4ae3a475c85edd3a774')
        self.assertEqual((s['profiles'],s['starts'],s['cut_starts'],s['stopped']),(30,2,1,[audit.SLOTS[0]]))
        self.assertEqual([k for k,v in s['modes'].items() if v['candidate']],['right_100'])
        self.assertEqual((s['modes']['original']['joint'],s['modes']['right_200']['exact']),(0,0))
        self.assertTrue(all(r['profiles']['original']['error_mm']<1.e-6 for r in rows.values()))
        rows[audit.SLOTS[2]]['profiles']['right_100']['dead'].pop()
        with self.assertRaises(ValueError):
            reserve.summarize(rows,cfg)

    def test_transfer_retains_early_failures(self):
        cfg,rows,s = self.verified(cross,'4dbfc828452522cefe064f359e59adebd7f00fa25fc105568b55603827ae4f3b')
        self.assertEqual((s['profiles'],s['starts'],s['modes']['reference']['joint']),(28,3,4))
        for x in rows.values():
            for k in cross.MODES:
                z = x['profiles'][k]
                self.assertEqual(z['alarms'],['psm1:weak'])
                self.assertLess(z['end'],414)
                self.assertIsNone(z['direct'])
                self.assertFalse(z['dead'] or z['exact'] or z['before'] or z['after'])
        for k in cross.MODES:
            start = np.broadcast_to(np.eye(3,4),(2,3,4)).copy()
            path = cross.trajectory(start,np.array([1.,0.,0.]),cfg['schedule'],k)
            np.testing.assert_allclose(path[60,:,0,3]*1000.,[1.5,-1.5],atol=1.e-9)
            np.testing.assert_allclose(path[-1,:,0,3]*1.e6*[-1.,1.],cross.MODES[k],atol=1.e-9)
        with self.assertRaises(ValueError):
            cross.trajectory(start,np.array([1.,0.,0.]),cfg['schedule'][1:],'right')

    def test_nominal_matched_cuts_and_readback_envelope(self):
        cfg,rows,s = self.verified(deep,'33b65603023d361ee27e9e4c8cad1b6bfeba1c64f625610dff7a81c4dda73056')
        self.assertEqual((s['starts'],s['robust_starts'],s['profiles']),(3,2,28))
        self.assertTrue(all(v['contacts']==v['exact']==4 for v in s['modes'].values()))
        self.assertEqual([s['modes'][k]['joint'] for k in ('reference','full','right')],[4,1,4])
        self.assertEqual(sum(v['joint'] for k,v in s['modes'].items() if k.startswith('corner_')),14)
        self.assertTrue(all(r['profiles']['reference']['error_mm']<1.e-6 for r in rows.values()))
        rows[audit.SLOTS[0]]['profiles']['right']['before'] = False
        with self.assertRaises(ValueError):
            deep.summarize(rows,cfg)

    def test_unchanged_shutter_and_motion_contract(self):
        for v in (trial,v2):
            spec = read(v.SPEC)
            self.assertEqual(v.PIN,sha(v.SPEC))
            self.assertEqual(spec['step_m'],.000025)
            self.assertEqual([spec[k] for k in ('start','middle','end')],[463,469,475])
            self.assertEqual((spec['updates'],spec['interval']),(6,2))
            self.assertFalse(spec['release'] or spec['cut_authority'] or spec['qualification'])
        self.assertEqual(v2.reader.META,loop.eye.META)
        self.assertEqual(v2.reader.FIELDS,('rgb','depth','valid'))
        self.assertEqual(v2.reader.support.DENSE[::2],loop.eye.aperture.LEVELS)
        self.assertEqual(v2.reader.support.DENSE[1::2],(1.75,2.25,2.75))

    def test_paired_live_result(self):
        p = HOME/v2.ID
        f = p/'fixture'
        self.assertEqual(sha(f/'summary.json'),'faad783850ca4f43e83aba1dd966a894753182aac14c3d8f88439b70a2da7456')
        self.assertEqual(read(f/'start.json')['physical'],sha(p/'lock.json'))
        self.assertEqual(read(f/'start.json')['paired'],sha(HOME/trial.ID/'lock.json'))
        self.assertEqual(sha(f/'start.json'),read(f/'lock.json')['start'])
        self.assertEqual(read(p/'registration.json')['binding']['return_feedback'],read(v2.SPEC))
        for key,value in read(f/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/key),value,key)
        rows = read(f/'scores.json')
        s = pair_audit.summarize(rows)
        self.assertEqual(read(f/'summary.json'),dict(s,physical=sha(p/'lock.json'),
                         lock=sha(f/'lock.json'),scores=sha(f/'scores.json')))
        self.assertEqual((s['steps'],s['matched_prefix'],s['paired_ticks'],s['images']),(1900,1852,1876,176))
        self.assertEqual((s['exact'],s['restored'],s['hold'],s['veto']),(4,3,1,0))
        self.assertEqual((s['improved'],s['lost'],s['repeat_requests']),(2,0,2))
        self.assertTrue(s['restoration_passed'])
        self.assertEqual(s['final_wider'],3)
        self.assertFalse(s['fixture_passed'])
        self.assertFalse(s['qualification'] or s['full_cuts'] or s['release'] or s['independent_trials'])
        for x in rows.values():
            self.assertTrue(all(x['exchange'].values()))
            self.assertEqual(x['views']['middle']['choice']['return_sides'],x['expected'])
            self.assertTrue(all(z['action']=='in_band' for w in x['physical']['windows']['end'] for z in w.values()))
        rows[audit.SLOTS[2]]['exchange']['nodes'] = False
        with self.assertRaises(ValueError):
            pair_audit.summarize(rows)

    def test_final_read_does_not_certify_recovery(self):
        cfg,rows,s = self.verified(repeat,'0c4cf9f84be406e1984b18c790103e80762ba9047657700ab2d22db14a7c56a3')
        self.assertEqual((s['support']['n'],s['support']['views']),(20,14))
        self.assertEqual((s['stage']['n'],s['stage']['views']),(32,26))
        self.assertEqual(s['end']['tests']['direction']['false'],2)
        for k in ('cycle','readback','joint'):
            self.assertEqual(s['support']['tests'][k],dict(actual=15,missed=0,false=0,exact=20))
            self.assertEqual(s['stage']['tests'][k],dict(actual=12,missed=0,false=0,exact=32))
        obs = dict(observed=True,channels={k:dict(span_px=[.1,.11],cycle_px=.1,mm=-.02)
                                           for k in ('texture','outline')})
        self.assertTrue(repeat.passes(obs,0,'direction'))
        self.assertFalse(repeat.passes(obs,0,'cycle'))
        self.assertFalse(repeat.passes(dict(observed=False),1,'direction'))
        rows[-1]['predictions']['cycle'][0] = not rows[-1]['predictions']['cycle'][0]
        with self.assertRaises(ValueError):
            repeat.summarize(rows,cfg)


if __name__=='__main__':
    unittest.main()
