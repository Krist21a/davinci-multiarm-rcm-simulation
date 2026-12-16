"""Test provisional reference ownership and same-shot surface evidence without simulator data."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis','task','learn','vision')]
import phase4_entry_contour_replay as v2
from phase4_entry_contour_replay import v1,contour,support,read,sha
from phase4_native_support import native,fsm


def alignment():
    return dict(row0=[0.,0.,.13],direction=[0.,1.,0.],opening=[-1.,0.,0.],entrance=[0.,-.005,.13])


def frame(tick=1):
    return dict(role='work',closed=True,stamp=tick*.05,focal=native.K[2],cam_R=np.eye(3).tolist(),cam_t=[0.]*3)


class Pipe:
    def __init__(self,**edits):
        self.image = np.empty((960,1280,3),np.uint8)
        self.depth = np.empty((960,1280),np.float32)
        self.edits = edits
        self.commits = []
        self.wakes = 0

    def request(self,q):
        if 'wake' in q:
            self.wakes += 1
            return dict(awake=True)
        if 'commit' in q:
            self.commits.append(q['commit'])
            return dict(committed=q['commit'])
        row = dict(state=q['state'],tick=q['tick'],epoch=q['epoch'],action='in_band',raw_action='in_band',
                   wall_ms=2.,e_out_mm=.12,MAD_out_mm=.15,staging=alignment())
        return dict(row,**self.edits)


class NativeReferences(unittest.TestCase):
    def setUp(self):
        self.data = (np.zeros((960,1280,3),np.uint8),np.full((960,1280),.13,np.float32),
                     np.ones((960,1280),bool))

    def test_single_use_and_no_stale_reference(self):
        pipe = Pipe()
        reader = native.Reader(pipe)
        self.assertTrue(reader.observe(native.ORDER[0],1,frame(),self.data)['accepted'])
        with self.assertRaisesRegex(fsm.Stop,'repeated'):
            reader.observe(native.ORDER[1],2,frame(2),self.data)
        self.assertTrue(reader.stopped)
        self.assertEqual(pipe.commits,[True])
        self.assertEqual(pipe.wakes,1)

    def test_missing_pose_late_or_noisy_measurement_cancel_reference(self):
        for change in [dict(staging=None),dict(e_out_mm=.120001),dict(MAD_out_mm=.15001),
                       dict(wall_ms=200.001),dict(e_out_mm=True),dict(raw_action='missing'),
                       dict(staging=dict(alignment(),entrance=[0.,.005,.13]))]:
            with self.subTest(change=change):
                pipe = Pipe(**change)
                reader = native.Reader(pipe)
                result = reader.observe(native.ORDER[0],1,frame(),self.data)
                self.assertFalse(result['accepted'] or result['commit'])
                self.assertEqual(pipe.commits,[False])
                with self.assertRaisesRegex(fsm.Stop,'closed support'):
                    reader.observe(native.ORDER[0],1,frame(),self.data)

    def test_mixed_response_is_cancelled_before_raise(self):
        pipe = Pipe(tick=3)
        reader = native.Reader(pipe)
        with self.assertRaisesRegex(fsm.Stop,'mismatched'):
            reader.observe(native.ORDER[0],1,frame(),self.data)
        self.assertEqual(pipe.commits,[False])
        self.assertTrue(reader.stopped)

    def test_invalid_buffers_and_wrong_stamp_do_not_wake(self):
        pipe = Pipe()
        with self.assertRaises(fsm.Stop):
            native.Reader(pipe).observe(native.ORDER[0],1,frame(2),self.data)
        self.data[2][0,0] = False
        with self.assertRaisesRegex(fsm.Stop,'buffers'):
            native.Reader(pipe).observe(native.ORDER[0],1,frame(),self.data)
        self.assertEqual(pipe.wakes,0)

    def test_work_view_alone_cannot_commit(self):
        pipe = Pipe(action='work',raw_action='work',view=[1,2],pose_accepted=True,chart={},tool=None)
        obs = native.Reader(pipe,work_only=True).observe(native.WORK,1,frame(),self.data)
        self.assertFalse(obs['accepted'])
        self.assertEqual(pipe.commits,[False])


class Surface(unittest.TestCase):
    def setUp(self):
        self.meta = dict(frame(),focal=960/np.tan(np.deg2rad(18)))
        self.digest = 'a'*64
        self.obs = dict(observed=True,bound=True,digest=self.digest,front_m=[0.,0.,.13],
                        u=[1.,0.,0.],v=[0.,1.,0.],length_mm=11.,samples=25)
        self.data = dict(call=dict(result=self.obs,ms=10.,late=False),digest=self.digest,stamp=.05,
                         ms=20.,staging=alignment())

    def test_ecm_transform_and_right_handed_axes(self):
        self.assertEqual(v1.decode(self.data,self.digest,self.meta),alignment())
        R = [[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
        row = v1.staging(self.obs,dict(self.meta,cam_R=R,cam_t=[.1,.2,.3]))
        np.testing.assert_allclose(row['entrance'],[.105,.2,.43])
        np.testing.assert_allclose(row['opening'],[0.,-1.,0.])
        np.testing.assert_allclose(row['direction'],[-1.,0.,0.])
        for key,value in [('length_mm',10.5),('length_mm',12.),('samples',23),
                          ('v',[1.,0.,0.]),('front_m',[0.,0.,np.nan])]:
            with self.assertRaises(ValueError):
                v1.staging(dict(self.obs,**{key:value}),self.meta)
        with self.assertRaises(ValueError):
            v1.staging(self.obs,dict(self.meta,cam_R=(-np.eye(3)).tolist()))

    def test_bad_binding_and_latency_are_not_correct_negatives(self):
        for field,value in [('bound',False),('digest','b'*64)]:
            data = deepcopy(self.data)
            data['call']['result'][field] = value
            data['staging'] = None
            self.assertFalse(v2.classify(data,self.digest,self.meta)['valid'])
        self.assertFalse(v2.classify(dict(self.data,ms=201.),self.digest,self.meta)['valid'])
        with self.assertRaises(ValueError):
            v2.classify(self.data,self.digest,dict(self.meta,stamp=.1))
        with self.assertRaises(ValueError):
            v2.classify(dict(self.data,staging=None),self.digest,self.meta)
        self.obs.update(observed=False)
        self.data['staging'] = None
        r = v2.classify(self.data,self.digest,self.meta)
        self.assertTrue(r['valid'])
        self.assertFalse(r['proposed'])

    def test_tilted_band_still_requires_every_pixel(self):
        u = np.arange(-24,25)
        edge = 99+np.rint(.2*u).astype(int)
        skin = np.arange(155,-1,-1)[:,None]<=edge
        contour.continuous(skin)
        for col,depth in [(0,4),(24,7),(48,10)]:
            gap = skin.copy()
            gap[155-edge[col]+depth,col] = False
            with self.assertRaises(contour.Unreadable):
                contour.continuous(gap)
        for col in (0,24,41):
            notch = skin.copy()
            notch[:155-edge[col]+7,col] = False
            with self.assertRaises(contour.Unreadable):
                contour.continuous(notch)

    def test_blank_never_supplies_geometry(self):
        inputs = np.zeros((1440,1920,3),np.uint8),np.full((1440,1920),.13,np.float32),np.ones((1440,1920),bool)
        self.assertEqual(contour.original.measure(inputs,None),dict(observed=False,reason='far_edge'))

    def test_preserved_refusals_and_complete_denominators(self):
        for ident,calculate in [(support.pilot.ID,support.summarize),(v1.ID,v1.summarize),
                                (v2.ID,lambda rows:v2.summarize(**rows))]:
            home = ROOT/'validation/task'/ident
            summary = read(home/'summary.json')
            self.assertEqual(sha(home/'scores.json'),summary['scores'])
            self.assertEqual(sha(home/'lock.json'),summary['lock'])
            self.assertEqual(sha(home/'start.json'),read(home/'lock.json')['start'])
            rows = read(home/'scores.json')
            calculated = calculate(rows)
            self.assertEqual(calculated,{k:summary[k] for k in calculated})
            self.assertFalse(summary['authority'] or summary['online'] or summary['new_families'])
            if ident==support.pilot.ID:
                self.assertEqual(list(summary['reached'].values()),[4,0,0,0])
                self.assertEqual(summary['detail'],4)
                self.assertFalse(summary['passed'] or summary['valid_ik'])
            elif ident==v1.ID:
                self.assertEqual(summary['views']['loaded_ready']['accurate'],3)
                self.assertEqual(rows['probe_1_0']['loaded_ready']['reason'],'wall')
            else:
                self.assertEqual(summary['ready_with_ik'],dict(frozen=4,calibrated=4))
                self.assertTrue(summary['passed'])
                self.assertEqual((summary['uncut'],summary['damaged'],summary['false_entries']),(16,88,0))
                one = next(iter(rows['controls'].values()))
                damaged = next(x for x in one.values() if not x['uncut'])
                damaged['valid'] = False
                self.assertFalse(calculate(rows)['passed'])
                damaged.update(valid=True,proposed=True)
                self.assertFalse(calculate(rows)['passed'])
                one.pop(next(iter(one)))
                with self.assertRaises(ValueError):
                    calculate(rows)


if __name__=='__main__':
    unittest.main()
