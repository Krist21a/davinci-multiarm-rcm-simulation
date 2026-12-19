"""Synthetic projection and refusal checks plus reconstruction of the locked comparison."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('analysis','vision','task','tests','learn')]
import phase4_jaw_origin_audit as study
from phase4_jaw_origin_audit import eye,read,sha


class JawOrigin(unittest.TestCase):
    def test_optical_axis_depth_and_sign(self):
        u = np.array([.96,0.,.28])
        xy = np.zeros((4,2,3))
        xy[:,:,2] = .13
        xy[:,:,1] = np.arange(-2,2)[:,None]*.001
        xy[:,1,0] = .012
        z = np.full((1088,1152),.13,np.float32)
        ref = (None,z,z>0.)
        centre = np.median(xy[:,0],axis=0)
        def match(f):
            return dict(valid=True,forward=dict(uv=f,score=1.,gap=1.),
                        backward=dict(uv=-f,score=1.,gap=1.),cycle_hd=0.)
        for shift in (-.00045,.0007):
            flow = eye.project(centre+u*shift)-eye.project(centre)
            with patch.object(eye.local,'track',return_value=match(flow)):
                offsets,v = eye.estimate(ref,ref,xy,xy,u)
                self.assertAlmostEqual(v['mm'],shift*1000.)
                np.testing.assert_allclose(offsets['transverse'],shift*1000.,atol=1.e-10)
                bad = z.copy()
                for x,y in np.rint(eye.project(xy[:2,1])).astype(int):
                    bad[y,x] += .004
                current = (None,bad,bad>0.)
                values,_ = eye.estimate(ref,current,xy,xy,u)
                for value in values.values():
                    self.assertEqual(eye.summarize(value)['action'],'missing')
                    self.assertEqual(np.isfinite(value).sum(),2)
            with patch.object(eye.local,'track',return_value=match(np.array([0.,10.]))):
                self.assertIsNone(eye.register(ref,ref,xy,u))
        invalid = (None,z,np.zeros_like(z,bool))
        self.assertIsNone(eye.register(invalid,ref,xy,u))

    def test_unknown_channel_or_unavailable_evidence(self):
        buf = BytesIO()
        d = {f'{k}_{i}':np.zeros(1) for i in range(3) for k in eye.FIELDS}
        np.savez(buf,axes=np.eye(3),half=.25,**d,nodes=np.ones(4))
        buf.seek(0)
        with np.load(buf,allow_pickle=False) as raw,self.assertRaises(ValueError):
            eye.evaluate(raw)
        ok = np.zeros(4)
        self.assertEqual(eye.decide([ok]*4)['action'],'in_band')
        for values in ([ok]*3+[ok+.121], [ok]*3+[np.full(4,np.nan)],
                       [ok+.10]*2+[ok-.10]*2,
                       [np.where(np.arange(4)==i,np.nan,ok) for i in range(4)]):
            self.assertEqual(eye.decide(values)['action'],'unresolved')

    def test_distinct_risks_and_passive_end(self):
        self.assertEqual(study.risk('in_band','overstretch_veto'),(True,True))
        self.assertEqual(study.risk('would_pull','in_band'),(True,False))
        self.assertEqual(study.risk('missing','overstretch_veto'),(False,False))
        self.assertEqual(study.category('resume','fourth_settled'),'placed')
        self.assertEqual(study.category('resume','fourth_post'),'terminal')
        self.assertEqual(study.category('recovery','third_park'),'third')
        for v in (-.12,.12):
            self.assertEqual(study.decision(dict(action='in_band',mm=v)),'in_band')
        self.assertEqual(study.decision(dict(action='missing',mm=None),.35),'missing')

    def test_rebuild_including_early_stops(self):
        p = study.HOME/study.ID
        self.assertEqual(sha(p/'start.json'),'3914e61098f789b287dfe39ba30f3497af283eefecfe19f1f6e4e65ffd7cf47e')
        self.assertEqual(sha(p/'lock.json'),'e6f5dab6cd6d93aea63c949d36f02733929291a4d2ba0420ca24bbdd55aa74f0')
        self.assertEqual(sha(p/'summary.json'),'44793480c0c71e424ec46aeeac09f24d140744e8462085e0c27af682ccb693ca')
        self.assertEqual(read(p/'start.json'),study.plan())
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        rows = read(p/'scores.json')
        s = study.summarize(rows)
        self.assertEqual(dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')),read(p/'summary.json'))
        self.assertEqual([s[k] for k in ('attempts','reached','n','unique','negatives')],[44,43,332,137,750])
        self.assertEqual(s['active']['metrics']['jaw_axis']['new_risks'],5)
        self.assertEqual(s['sections']['terminal']['metrics']['jaw_axis']['missed_veto'],30)
        self.assertEqual(s['eligible'],[])
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        rows['phase4_split_recovery_v1'][study.SLOTS[-1]]['frames'].pop()
        with self.assertRaisesRegex(ValueError,'omitted frame'):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
