"""Fixed approach, separate visual origins and immutable off-line comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_recovered_stage_audit as audit
from phase4_recovered_stage_audit import (trial,capture,SLOTS,BRANCHES,HOME,ROOT,ID,read,sha,stationary)
import phase4_recovered_stage_gallery as gallery


def sample():
    radii = dict.fromkeys(audit.stage.METHODS,.01)
    local = {k:dict(action='in_band',mm=0.,mad=.02,rows=[4,5,6]) for k in stationary.eye.LOCAL}
    view = dict(images=['arrival','hd'],ms=1.,negatives=2,local=local)
    def pair(name):
        readings = {k:dict(sides=[.01,-.01],mm=0.,state='quiet') for k in radii}
        interval = stationary.eye.uncertainty.screen(dict.fromkeys(radii,0.),radii)
        return dict(images=['arrival',name,name+'_wide','hd','wide'],measurements=readings,
                    ms=2.,authority=False,missing=4,uncertainty=interval)
    return view,{k:pair(k) for k in audit.ORIGINS},radii


class RecoveredStage(unittest.TestCase):
    def test_locked_profile(self):
        cfg = read(capture.SPEC)
        self.assertEqual(sha(capture.SPEC),capture.PIN)
        self.assertEqual(cfg['slots'],list(SLOTS))
        self.assertEqual(cfg['branches'],list(BRANCHES))
        self.assertEqual(cfg['steps'],[515,521,527])
        self.assertEqual((cfg['loaded'],cfg['origins'],cfg['limit_mm'],cfg['minimum_depth_mm']),
                         (144,[353,484],.12,2.5))
        self.assertFalse(cfg['authority'] or cfg['qualification'] or cfg['independent_trials'])
        for name,mm in zip(BRANCHES,cfg['targets_mm'],strict=True):
            for i in range(7):
                self.assertTrue(np.allclose(np.array(trial.crossing(name,i))*1000.,np.array(mm)*i/6))
        for name,i in [('both_out',0),('hold',-1),('both_in',7),('hold',True)]:
            with self.assertRaises(ValueError):
                trial.crossing(name,i)
        self.assertEqual(sha(HOME/cfg['source']/'lock.json'),cfg['physical'])
        for k,v in cfg['parents'].items():
            self.assertEqual(sha(HOME/k/'summary.json'),v)

    def test_no_controller_authority(self):
        w = object.__new__(trial.World)
        w.testing = w.locked = True
        for verb in ('setToolPose','setRCMTarget','setGrip','setToolTarget','homeRCM'):
            with self.assertRaises(ValueError):
                w.call(verb)
        with patch.object(trial.RecoveryWorld,'steps',autospec=True) as parent:
            for pending,steps,index,target in ((1,2,0,[0,0]),(2,1,0,[0,0]),(2,2,6,[0,0]),(2,2,0,None)):
                w.next_arm,w.update,w.fixture_command = pending,index,target
                with self.assertRaises(ValueError):
                    w.steps(steps)
            parent.assert_not_called()

    def test_missing_or_stale_inputs(self):
        local,pairs,radii = sample()
        decide = trial.observer.decide
        result = decide(local,pairs,radii)
        self.assertTrue(all(result['tests'].values()))
        self.assertFalse(result['authority'])
        audit.confirmed_report(dict(result,pairs=pairs,local=local),radii)
        for i in range(5):
            changed = deepcopy(pairs)
            changed['restart']['images'][i] = 'other' if i in (0,3,4) else pairs['park']['images'][i]
            with self.assertRaises(ValueError):
                decide(local,changed,radii)
        for k in radii:
            for i in range(2):
                v = deepcopy(pairs)
                m = v['park']['measurements'][k]
                m['sides'][i] = None
                m.update(mm=None,state='unresolved')
                v['park']['uncertainty'] = stationary.eye.uncertainty.screen(
                    {a:b['mm'] for a,b in v['park']['measurements'].items()},radii)
                x = decide(local,v,radii)['tests']
                self.assertTrue(x['restart'])
                self.assertFalse(x['park'] or x['both'])
        for k in local['local']:
            for attr,value in (('mad',.151),('mm',.121),('rows',[4,5]),('rows',[4,4,5]),('mm',float('nan'))):
                alt = deepcopy(local)
                alt['local'][k][attr] = value
                self.assertFalse(any(decide(alt,pairs,radii)['tests'].values()))

    def test_offsetting_bilateral_motion(self):
        local,pairs,radii = sample()
        for name in pairs:
            pairs[name]['measurements']['wide_outline']['sides'] = [.15,-.15]
        result = trial.observer.decide(local,pairs,radii)
        self.assertTrue(result['states']['park']['consistent']['width'])
        self.assertFalse(result['tests']['park'] or result['tests']['restart'] or result['tests']['both'])

    def test_different_origins_do_not_rezero_the_grasp(self):
        tcp = np.zeros((527,2,3,4))
        tcp[483:,:,0,3] = .00015
        a = dict(tcp=tcp,u=np.array([1.,0.,0.]),nodes=np.zeros((527,8,24,3)))
        loaded = audit.spans(a['nodes'][143],a['nodes'][514])
        self.assertFalse(audit.comparison(a,515,353,loaded)['reference'])
        self.assertTrue(audit.comparison(a,515,484,loaded)['reference'])
        loaded['right']['action'] = 'would_pull'
        self.assertFalse(audit.comparison(a,515,484,loaded)['reference'])

    def test_paired_receipts_and_frozen_design(self):
        root = HOME/ID
        report = root/'review'
        start = read(report/'start.json')
        self.assertEqual(start['config'],read(capture.SPEC))
        self.assertEqual(start['installation'],audit.INSTALL)
        self.assertFalse(start['authority'] or start['qualification'])
        self.assertEqual(sha(report/'start.json'),read(report/'lock.json')['start'])
        for k,s in start['inputs'].items():
            self.assertEqual(sha(ROOT/k),s,k)
        original = read(HOME/capture.parent.ID/'registration.json')
        for group in BRANCHES:
            p = root/group
            files = read(p/'lock.json')
            self.assertEqual(sha(p/'lock.json'),start['physical'][group])
            self.assertEqual(sha(p/'registration.json'),files['registration.json'])
            self.assertEqual(sha(p/'outcomes.json'),files['outcomes.json'])
            self.assertEqual(read(p/'outcomes.json'),dict.fromkeys(SLOTS,'completed'))
            registration = read(p/'registration.json')
            self.assertEqual(registration['binding']['recovered_stage'],dict(start['config'],branch=group))
            self.assertEqual(registration['cases'],{n:original['cases'][n] for n in SLOTS})
            self.assertEqual(list(capture.conditions(registration)),list(SLOTS))
            self.assertEqual(len(start['sweeps'][group]),12)
            for module in (capture,trial,trial.observer):
                path = Path(module.__file__)
                self.assertEqual(registration['acquisition_sources'][path.relative_to(ROOT).as_posix()],sha(path))
            for n in SLOTS:
                for k in (*audit.HD,*audit.WIDE,'support','split_wide_0','split_wide_5','recovery_4'):
                    self.assertEqual(len(files[n+'/'+k+'.npz']),64)
        summary = read(report/'summary.json')
        self.assertEqual(sha(report/'summary.json'),'9b017b60cce0bf2a06d843e183cb625872a3f3b60b69c36bdf0bf16943c706e1')
        self.assertEqual(sha(report/'scores.json'),summary['scores'])
        self.assertEqual(sha(report/'lock.json'),summary['lock'])
        cases = read(report/'scores.json')
        got = audit.summarize(cases,start['radii'])
        self.assertEqual(summary,dict(got,physical=start['physical'],scores=summary['scores'],lock=summary['lock']))
        self.assertEqual((got['matched'],got['verified_bites'],got['steps'],got['pairs']),(8,16,4216,48))
        self.assertEqual((got['all_frames']['distinct_histories'],got['post']['n'],got['post']['normal']),(9,16,6))
        self.assertEqual(got['post']['methods']['both'],dict(accepted=8,true=6,false=2,missed=0))
        self.assertFalse(any(got['further_review'].values()) or got['authority'] or got['independent_trials'])
        self.assertEqual(got['autonomous_completions'],0)
        for branch,seq in cases.items():
            for n,c in seq.items():
                self.assertEqual((c['prefix']['images'],c['prefix']['different']),(44,[]))
                for row in c['rows']:
                    miss = row['tests']['both'] and not row['reference']
                    self.assertEqual(miss,branch=='right_out' and row['tick']==521)
                    if miss:
                        self.assertEqual([k for k,v in row['actual']['park']['required'].items() if not v],['right'])

    def test_unsupported_or_corrupt_score(self):
        report = HOME/ID/'review'
        radii = read(report/'start.json')['radii']
        data = read(report/'scores.json')
        for path,key,value in ((['rows',1],'reference',False),(['rows',1,'tests'],'both',False),
                       (['physical','samples',0,'psm1'],'kept',2),(['physical','samples',1,'psm3'],'drift_mm',.15),
                       (['prefix','flags'],'nodes',False),(['rows',0,'actual','park','required'],'arms',False),
                       (['rows',0,'pairs','park'],'missing',0)):
            other = deepcopy(data)
            node = other['hold'][SLOTS[0]]
            for index in path:
                node = node[index]
            node[key] = value
            with self.assertRaises(ValueError):
                audit.summarize(other,radii)


class PeakReplay(unittest.TestCase):
    def test_historical_matches(self):
        code = gallery.peaks
        p = HOME/code.audit.ID
        data,start = read(p/'scores.json'),read(p/'start.json')
        summary = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'4ad6fdca6527eb72312f86cf8d333a89b84e0ec58b69978f1de3b7383a5007d2')
        self.assertEqual(sha(p/'scores.json'),summary['scores'])
        self.assertEqual(sha(p/'lock.json'),summary['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(Path(code.__file__)),summary['scorer'])
        self.assertEqual(summary['lock'],code.MOTION)
        self.assertEqual(sha(HOME/code.REFRESH/'summary.json'),code.SUPPORT)
        self.assertEqual(start['parents'],code.audit.PINS)
        for k,pin in start['parents'].items():
            self.assertEqual(sha(HOME/k/'summary.json'),pin)
        for k,pin in start['inputs'].items():
            self.assertEqual(sha(ROOT/k),pin)
        pred = {g:{n:[x['observation'] for x in seq] for n,seq in cases.items()} for g,cases in data.items()}
        self.assertEqual(code.evaluate(pred),data)
        result = code.result(data)
        self.assertEqual({k:summary[k] for k in result},result)
        self.assertEqual(result['changed_local_readings'],3)
        self.assertEqual(result['negative_controls'],128)
        self.assertEqual(result['post']['two_readings']['center'],dict(true=4,false=0,missed=2))
        self.assertEqual(result['post']['two_readings']['joint'],dict(true=6,false=2,missed=0))
        self.assertEqual(result['earlier']['comparison']['center'],dict(true=3,false=0,missed=1))
        self.assertFalse(result['authority'] or result['qualification'] or result['independent_trials'])
        other = deepcopy(data)
        other[ID+'/hold'][SLOTS[0]][1]['images'][1] = other[ID+'/hold'][SLOTS[0]][0]['images'][1]
        with self.assertRaises(ValueError):
            code.result(other)

    def test_unobserved_sides_stale_peak_and_ties(self):
        code = gallery.peaks.audit
        obs = read(HOME/code.ID/'scores.json')[ID+'/hold'][SLOTS[0]][1]['observation']
        axis = np.asarray(obs['axis'])
        self.assertTrue(code.eye.screen(obs['pairs'],axis)['center'])
        for name in code.eye.shaft.SIDES:
            for feature in code.eye.FEATURES:
                pairs = deepcopy(obs['pairs'])
                pairs[name][feature] = dict(mm=None)
                z = code.eye.screen(pairs,axis)
                self.assertFalse(z['center'] or z['bracket'] or z['authority'])
                for x in (.5,-.5,.6,-.6):
                    pairs = deepcopy(obs['pairs'])
                    signal = pairs[name][feature]
                    signal['forward']['uv'] = [x,0.]
                    signal['reverse']['uv'] = [-x,0.]
                    signal['cycle_px'] = 0.
                    self.assertFalse(code.eye.screen(pairs,axis)['center'])
        with self.assertRaises(ValueError):
            code.eye.screen(obs['pairs'],np.zeros(3))


if __name__=='__main__':
    unittest.main()
