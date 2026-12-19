"""Replay exposure identity, continuous support, contact loss and fixed-travel controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_still_pair_audit as audit
import phase4_traction_shares as shares
import phase4_return_shares as recovery
from phase4_still_pair_audit import run,trial,KEYS,ID,ROOT,read,sha,SLOTS
from run_phase4_still_pair_v2 import HOME


class StillPair(unittest.TestCase):
    def test_restart_conditions(self):
        cfg = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(sha(run.failed.SPEC),run.failed.PIN)
        self.assertEqual(cfg,dict(read(run.failed.SPEC),id=ID,repeat_of=run.failed.ID,
            interruption=sha(HOME/run.failed.ID/'lock.json'),correction=cfg['correction']))
        self.assertEqual(cfg['steps'],list(trial.TIMES))
        self.assertEqual(cfg['slots'],list(SLOTS))
        self.assertEqual(read(HOME/run.failed.ID/'outcomes.json'),dict.fromkeys(SLOTS,'rejected'))
        self.assertFalse(cfg['authority'] or cfg['qualification'] or cfg['independent_trials'])

    def test_repeated_image_or_changed_anchoring(self):
        def shot(i):
            return dict(summary=dict(current=dict(ids=['loaded',str(i)]),authority=False,eligible=True,
                    reading=dict(anchors=['a','b','c','d','e'],hd='hd'+str(i),wide='wide'+str(i))))
        items = dict(zip(KEYS,[shot(1),shot(2)],strict=True))
        self.assertTrue(trial.double(items))
        for tag in KEYS:
            bad = deepcopy(items)
            bad[tag]['summary']['eligible'] = False
            self.assertFalse(trial.double(bad))
            for change in ('authority','wide','hd','anchors','loaded'):
                bad = deepcopy(items)
                other = items[KEYS[1-KEYS.index(tag)]]['summary']
                m = bad[tag]['summary']
                if change=='authority':
                    m['authority'] = True
                elif change=='loaded':
                    m['current']['ids'][0] = 'unseen'
                elif change=='anchors':
                    m['reading']['anchors'][1] = 'unseen'
                else:
                    m['reading'][change] = other['reading'][change]
                with self.assertRaises(ValueError):
                    trial.double(bad)
        with self.assertRaises(ValueError):
            trial.double({KEYS[0]:items[KEYS[0]]})

    def test_unchanged_endpoint_insufficient(self):
        # A last-step return is insufficient even with zero displacement at both ends.
        rest = dict.fromkeys(audit.ARMS,'constant')
        state = dict(recovery=dict(epoch=63,increments=[dict(end=482)],observed=['a','b']),
            a=dict(arms=rest),b=dict(arms=rest),resume=dict(arms=rest),
            cycles={'2':dict(actions=[dict(before=rest,after=rest,position=15+i,steps=499+16*i)
                                      for i in range(2)])},
            still=dict(epoch=63,views={k:dict(arms=rest) for k in KEYS}))
        poses = np.zeros((516,2,3,4))
        poses[501,1,0,3] = .00015
        with self.assertRaisesRegex(ValueError,'intermediate motion'):
            audit.history(state,{},dict(nodes=None,u=None,v=None,tcp=poses))

    def test_total_opening(self):
        initial = np.tile(np.eye(3,4),(2,1,1))
        u = np.array([.6,.8,0.])
        for k in shares.LEVELS:
            for label,frac in shares.PROFILES.items():
                poses = shares.poses(initial,u,k,label)
                self.assertEqual(poses.shape,(4*k+12,2,3,4))
                np.testing.assert_array_equal(poses[-1],initial)
                np.testing.assert_allclose(poses[:,:,:,3]@np.array([-.8,.6,0.]),0.,atol=1.e-12)
                want = np.zeros(2) if frac is None else np.array([-frac,100-frac])*k*.025/100.
                np.testing.assert_allclose(1000.*poses[2*k-1,:,:,3]@u,want,atol=1.e-12)
                for i in range(2*k):
                    np.testing.assert_array_equal(poses[2*i],poses[2*i+1])
        for k,label in ((6,'missing'),(10,'right')):
            with self.assertRaises(ValueError):
                shares.poses(initial,u,k,label)

    def test_reproduce_all_checks(self):
        folder = HOME/ID
        p = folder/'review'
        spec = read(p/'start.json')
        self.assertEqual(sha(p/'summary.json'),'dfd73a36c97decfc49de215b880c193ec0f5f52e1adc3258597b1e5482527a51')
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(folder/'registration.json'),read(folder/'lock.json')['registration.json'])
        self.assertEqual(sha(folder/'lock.json'),spec['physical'])
        self.assertEqual(spec['config'],read(run.SPEC))
        self.assertTrue(all(sha(ROOT/k)==v for k,v in spec['inputs'].items()))
        cases = read(p/'scores.json')
        result = audit.summarize(cases,spec['radii'])
        self.assertEqual(read(p/'summary.json'),dict(result,scores=sha(p/'scores.json'),
                         lock=sha(p/'lock.json'),physical=spec['physical']))
        self.assertEqual([result[k] for k in ('attempts','complete','matched','steps')],[2,2,2,1032])
        self.assertFalse(result['authority'] or result['independent_trials'] or result['autonomous_completions'])
        self.assertEqual([result[k] for k in ('original_accepted','within_band','eligible','pairs')],[0,4,2,0])
        self.assertEqual([result[k] for k in ('supported_pairs','deployed_preparation','distinct_histories')],[2,2,1])
        self.assertFalse(result['screen_passed'])
        for label in ('slip','support','arm','image','decomposition','optical'):
            altered = deepcopy(cases)
            first = altered[SLOTS[0]]
            row = first['rows'][KEYS[0]]
            if label=='slip':
                first['samples'][3]['slip_mm'] = .15
            if label=='support':
                first['samples'][0]['deep'] = 1
            if label=='arm':
                row['restart']['arms'][0] = .02
            if label=='image':
                row['ids'][0] = 'old'
            if label=='decomposition':
                row['contributions']['original']['surface']['error']['outer_ray'] += .1
            if label=='optical':
                row['summary']['eligible'] = not row['summary']['eligible']
            with self.assertRaises(ValueError,msg=label):
                audit.summarize(altered,spec['radii'])

    def test_equal_dose_archive(self):
        p = HOME/shares.ID
        cfg = read(p/'start.json')
        self.assertEqual(sha(p/'summary.json'),'8d33f0e74a68b595d8d5ae85e4a62d7d13a1ebb530848c9c80968ed6ecd3f1ed')
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(HOME/shares.parent.ID/'summary.json'),cfg['parent'])
        self.assertTrue(all(sha(ROOT/k)==v for k,v in cfg['inputs'].items()))
        rows = read(p/'scores.json')
        result = shares.summarize(rows,cfg)
        self.assertEqual(read(p/'summary.json'),dict(result,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertEqual([result[k] for k in ('total','repeated_controls','distinct_states')],[72,36,4])
        self.assertFalse(result['authority'] or result['independent_trials'] or result['autonomous_completions'])
        self.assertEqual(result['mechanical_candidates'],['quarter'])
        self.assertEqual([v['complete'] for v in result['overall'].values()],[12,12,12,10,6,4])
        self.assertEqual(result['overall']['quarter']['outside_peak'],12)
        self.assertEqual(result['overall']['quarter']['better_than_equal'],0)
        group = next(iter(rows.values()))['profiles']['6']
        group['hold']['shift_mm']['peak'][0] = .01
        with self.assertRaises(ValueError):
            shares.summarize(rows,cfg)
        del group['right']
        with self.assertRaises(ValueError):
            shares.summarize(rows,cfg)

    def test_return_sharing_endpoint_and_order(self):
        raw = np.tile(np.eye(3,4),(515,2,1,1))
        u = np.array([1.,0.,0.])
        raw[464:482,:,0,3] = np.outer(np.repeat(np.arange(1,10),2)/30000.,[-1.,1.])
        raw[482:] = raw[481]
        for mode in recovery.MODES:
            poses,travel = recovery.trajectory(raw,u,mode)
            np.testing.assert_array_equal(poses[:111],raw[353:464])
            np.testing.assert_array_equal(poses[127:],raw[480:])
            np.testing.assert_array_equal(poses[:,:,:,:3],raw[353:,:,:,:3])
            np.testing.assert_allclose(np.sum(travel,axis=1),np.arange(1,10)/15.)
            target = np.asarray(recovery.MODES[mode])/60.
            delta = np.diff(travel,axis=0,prepend=np.zeros((1,2)))
            np.testing.assert_allclose(delta[:,0],target)
            self.assertTrue(np.all(delta>0.) and np.max(delta)<=.05+1.e-12)
        raw[475,1,0,3] += .0001
        with self.assertRaises(ValueError):
            recovery.trajectory(raw,u,'equal')

    def test_final_return_archive(self):
        p = HOME/recovery.ID
        cfg = read(p/'start.json')
        self.assertEqual(sha(p/'summary.json'),'50c38eb3b6399f156f1f7e4a61fd38111e92033dbf576e5163387aca73f6d11c')
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(HOME/shares.ID/'summary.json'),cfg['parent'])
        self.assertEqual(sha(HOME/recovery.PARENT/'lock.json'),cfg['physical'])
        self.assertTrue(all(sha(ROOT/k)==v for k,v in cfg['inputs'].items()))
        rows = read(p/'scores.json')
        result = recovery.summarize(rows,cfg)
        self.assertEqual(read(p/'summary.json'),dict(result,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertEqual([result[k] for k in ('trials','cases','origins')],[15,3,2])
        self.assertEqual(result['excluded'],['probe_0_0'])
        self.assertTrue(all(v['unchanged']==7 and v['complete']==3 and not v['candidate']
                            for v in result['profiles'].values()))
        self.assertFalse(result['authority'] or result['independent_trials'])
        record = next(iter(rows.values()))['profiles']['right_pulse']
        record['travel'][0][0] += .05
        with self.assertRaises(ValueError):
            recovery.summarize(rows,cfg)


if __name__=='__main__':
    unittest.main()
