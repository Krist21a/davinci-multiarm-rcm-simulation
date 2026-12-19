"""Synthetic observability, optical isolation and sealed paired diagnostics."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_surface_motion as trial
import phase4_parked_motion as parked
import phase4_held_residual as held
from phase4_surface_motion import previous,eye,HOME,ROOT,sha,read


def fixture():
    x = np.zeros((4,2,3))
    x[:,1,0] = 11.
    x[:,:,1] = np.arange(4)[:,None]
    x[:,:,2] = 135.
    return x


def motion(mm):
    def vector(x):
        return dict(mm=[x,0.,0.])
    return {str(r):[[vector(mm),vector(-mm)],[vector(0.),vector(0.)]] for r in eye.RADII}


class Split(unittest.TestCase):
    def test_ray_depth_separation(self):
        anchor = fixture()[0]
        a = np.array([[1.,0.,134.],[1.,0.,135.]])
        for p in (a,a[::-1]):
            q = previous.split(p,anchor[1],anchor)
            self.assertAlmostEqual(q['gap_mm'],q['depth_mm']+q['ray_mm'])
        same = np.array([[0.,0.,130.],[0.,0.,135.]])
        self.assertAlmostEqual(previous.split(same,anchor[1],anchor)['ray_mm'],0.)
        lateral = np.array([[1.,0.,135.],[0.,0.,135.]])
        q = previous.split(lateral,anchor[1],anchor)
        self.assertAlmostEqual(q['depth_mm'],0.)
        self.assertAlmostEqual(q['ray_mm'],1.)
        for v in (np.nan,0.,-1.):
            lateral[0,2] = v
            with self.assertRaises(ValueError):
                previous.split(lateral,anchor[1],anchor)

    def test_row_evidence(self):
        p = HOME/previous.ID
        cfg,rows,summary = [read(p/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(p/'summary.json'),trial.PIN)
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertTrue(all(sha(ROOT/k)==v for k,v in cfg['inputs'].items()))
        self.assertEqual(dict(previous.summarize(rows,cfg),scores=sha(p/'scores.json'),
                              lock=sha(p/'lock.json')),summary)
        self.assertEqual((summary['unique'],summary['pairs']['n'],summary['pairs']['ray_larger']),(34,66,58))
        group = next(iter(rows.values()))
        seq = next(iter(group.values()))
        seq[0]['rows'][0]['depth_mm'] += .1
        with self.assertRaises(ValueError):
            previous.summarize(rows,cfg)


class Replay(unittest.TestCase):
    def test_paired_optical_inputs(self):
        p = HOME/trial.ID
        cfg,rows,summary = [read(p/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(p/'summary.json'),parked.PIN)
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertTrue(all(sha(ROOT/k)==v for k,v in cfg['inputs'].items()))
        self.assertEqual(dict(trial.summarize(rows,cfg),scores=sha(p/'scores.json'),
                              lock=sha(p/'lock.json')),summary)
        self.assertFalse(summary['authority'] or summary['qualification'])
        self.assertEqual(summary['views']['n'],73)
        self.assertEqual(summary['unique']['n'],57)
        self.assertTrue(all(not q['no_false_quiet'] for q in summary['screen'].values()))
        self.assertEqual(summary['unique']['methods']['joint']['false_quiet'],1)
        self.assertEqual(trial.schedule(trial.FRESH,'probe_3_0'),[('third_confirm',500)])
        del rows[trial.NORMAL]['probe_0_0'][-1]
        with self.assertRaises(ValueError):
            trial.summarize(rows,cfg)

    def test_parked_pairs_and_negative_controls(self):
        p = HOME/parked.ID
        cfg,rows,summary = [read(p/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(p/'summary.json'),'e9cc393902eeea3bdf636bfdf58d50d6ce86c0803414e07bf8c52fa7a88b6bf6')
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertTrue(all(sha(ROOT/k)==v for k,v in cfg['inputs'].items()))
        self.assertEqual(dict(parked.summarize(rows,cfg),scores=sha(p/'scores.json'),
                              lock=sha(p/'lock.json')),summary)
        self.assertFalse(summary['authority'] or summary['qualification'])
        u = summary['unique']
        self.assertEqual((u['n'],u['paired']['n'],u['paired']['moving']),(44,40,28))
        self.assertEqual((u['parked']['joint']['quiet']['abnormal'],u['wide']['abnormal']),(3,0))
        self.assertEqual(u['wide'],u['parked']['joint']['combined'])
        self.assertEqual(u['wide'],u['parked']['contour']['combined'])
        self.assertIsNone(parked.wide_tag(trial.NORMAL,'third_settled'))
        self.assertNotIn(trial.FRESH,rows)
        for k,v in (('wide',True),('stationary',False),('images',['a','a'])):
            altered = deepcopy(rows)
            altered[trial.NORMAL]['probe_0_0'][0][k] = v
            with self.assertRaises(ValueError):
                parked.summarize(altered,cfg)

    def test_held_reference_is_not_recovery(self):
        p = HOME/held.ID
        cfg,rows,summary = [read(p/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(p/'summary.json'),'da06a263ad15d6f9f51ca8bae3a93e63e1a1667ea0a3a3b6e534b94529ae0d60')
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertTrue(all(sha(ROOT/k)==v for k,v in cfg['inputs'].items()))
        self.assertEqual(dict(held.summarize(rows),scores=sha(p/'scores.json'),
                              lock=sha(p/'lock.json')),summary)
        u = summary['unique']
        self.assertEqual((u['total']['n'],u['total']['anomaly'],summary['histories']),(20,8,17))
        for mode in eye.MODES:
            self.assertEqual(u[mode]['reset'],u['total'])
            self.assertEqual(u[mode]['with_wide']['anomaly'],0)
        self.assertEqual(u['wide']['normal'],5)
        self.assertEqual(u['joint']['consecutive']['anomaly'],7)
        self.assertFalse(summary['authority'] or summary['qualification'])
        case = next(iter(next(iter(rows.values())).values()))
        case['wide'] = not case['wide']
        case['methods']['contour']['tests']['reset'] = False
        with self.assertRaises(ValueError):
            held.summarize(rows)

    def test_consecutive_wide_is_a_veto(self):
        a,b,c = 'in_band','unresolved','would_pull'
        self.assertEqual(held.tests([a,a,b],False),dict(reset=False,original=True,
                                                       consecutive=True,with_wide=False))
        self.assertTrue(held.tests([a,a,c],True)['with_wide'])
        self.assertFalse(held.tests([b,a,a],True)['consecutive'])
        self.assertFalse(held.tests([a,c,a],True)['original'])
        for states,v in [([a,a],True),([a,None,a],True),([a,a,a],1)]:
            with self.assertRaises(ValueError):
                held.tests(states,v)

    def test_closed_pose_and_camera(self):
        lens = dict(width=1152,height=1088,angle=.385)
        first = dict(q=[0.]*6,jaws=[0.,0.],shutter=dict(during=lens),lens={},stamp=5.,digest='a')
        second = dict(first,digest='b')
        parked.camera(first,second)
        for k,value in [('stamp',4.),('digest','a'),('jaws',[0.,1.]),('q',[0.]*5+[.01]),
                        ('shutter',dict(during=dict(lens,angle=.38)))]:
            with self.assertRaises(ValueError):
                parked.camera(first,dict(second,**{k:value}))
        physical = dict(arms=dict(psm2=dict(q=first['q'],joints=first['jaws'])),
                        shutter={},lens=dict(during=lens),stamp=6.,digest='c')
        parked.camera(first,physical)
        physical['arms']['psm2']['joints'] = [.01,0.]
        with self.assertRaises(ValueError):
            parked.camera(first,physical)


class Camera(unittest.TestCase):
    def test_singular_and_misaligned(self):
        rows = np.tile([1.,0.,0.,.03],(25,1))
        self.assertIsNone(eye.solve([rows],3))
        self.assertIsNone(eye.solve([rows],2))
        A = np.repeat(np.eye(3),8,axis=0)
        dx = np.array([.05,-.02,.1])
        rows = np.c_[A,A@dx]
        np.testing.assert_allclose(eye.solve([rows],3)[0],dx,atol=1.e-12)
        self.assertIsNone(eye.solve([rows,rows[:5]],3))
        rows[1,2] = np.nan
        self.assertIsNone(eye.solve([rows],3))

    def test_native_edge_translation(self):
        def view(d):
            y,x = np.ogrid[:eye.SHAPE[0],:eye.SHAPE[1]]
            rgb = np.zeros((*eye.SHAPE,3),np.uint8)
            rgb[(x-576-d)**2+(y-544)**2<32**2] = [220,110,125]
            z = np.full(eye.SHAPE,.135,np.float32)
            return rgb,z,z>0.
        point = np.array([0.,0.,135.])
        centre = eye.project(point)
        a,b = [eye.patch(view(i),centre) for i in (0,3)]
        for mode in ('contour','joint'):
            pos = eye.estimate(a,b,point,48,mode)
            neg = eye.estimate(b,a,point,48,mode)
            expected = -3.*point[2]/eye.K[0]
            np.testing.assert_allclose(pos['mm'],[expected,0.,0.],atol=.007)
            np.testing.assert_allclose(neg['mm'],[-expected,0.,0.],atol=.007)
        self.assertIsNone(eye.estimate(a,b,point,48,'depth'))
        self.assertIsNone(eye.patch(view(0),np.array([0.,0.])))

    def test_unknown_if_missing_disagreement_or_bad_cycle(self):
        sample = fixture()
        for mm,expected in ((.05,'in_band'),(.20,'would_pull'),(-.20,'overstretch_veto')):
            m = eye.assess(sample,sample,motion(mm))
            self.assertEqual(m['state'],expected)
            self.assertTrue(all(q['rows']==[4,5,6,7] for q in m['widths']))
        key = str(eye.RADII[0])
        for value in (None,dict(mm=[.3,0.,0.]),dict(mm=[-.4,0.,0.])):
            data = motion(.01)
            data[key][0][1] = value
            self.assertEqual(eye.assess(sample,sample,data)['state'],'unresolved')
        data = motion(.21)
        data[key] = motion(.01)[key]
        self.assertEqual(eye.assess(sample,sample,data)['state'],'unresolved')

    def test_no_reused_shutter_or_silent_missing_rows(self):
        x = fixture()
        z = np.full(eye.SHAPE,.135,np.float32)
        blank = (np.zeros((*eye.SHAPE,3),np.uint8),z,z>0.)
        with self.assertRaises(ValueError):
            eye.observe(x,x,blank,blank)
        other = (blank[0],z+.00001,blank[2])
        result = eye.observe(x,x,blank,other)
        self.assertTrue(all(m['state']=='unresolved' for m in result['methods'].values()))
        self.assertFalse(result['authority'])
        trial.validate(result,x,x,result['images'])
        with self.assertRaises(ValueError):
            trial.validate(result,x,x,result['images'][::-1])
        fake = deepcopy(result)
        fake['methods']['joint']['state'] = 'in_band'
        with self.assertRaises(ValueError):
            trial.validate(fake,x,x,result['images'])
        x[:2,0] = 0.
        self.assertEqual(eye.measure(x,x)['action'],'missing')
        with self.assertRaises(ValueError):
            eye.observe(x,x,blank,other)


if __name__=='__main__':
    unittest.main()
