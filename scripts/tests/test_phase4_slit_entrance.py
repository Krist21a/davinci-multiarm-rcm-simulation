"""Offline verification from small receipts. No simulator, external archive or motion permission."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_slit_entrance_score as scorer
from phase4_slit_entrance_audit import (eye,trial,cut,source,ROOT,HOME,SLOTS,read,sha,
                                          condition,ID,TICKS,proximity,labels)

BASE = HOME/ID
PIN = 'cc8003509dda18f62d3a2776fdfce4b6e0b37f4a06b127ef82dc2c6e83400625'


class SlitEntranceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.rows = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')
        cls.station = read(HOME/trial.ID/'registration.json')['station']

    def test_sealed_inputs(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.cfg['poses'],sha(HOME/cut.ID/'lock.json'))
        self.assertEqual(self.cfg['optical'],sha(HOME/trial.ID/'audit/lock.json'))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        payload = json.dumps({n:r['observation'] for n,r in self.rows.items()},allow_nan=False,indent=2)+'\n'
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),
                         predictions=sha256(payload.encode()).hexdigest()))
        self.assertEqual(self.summary,dict(scorer.summarize(self.rows,self.cfg),
                         scorer=sha(Path(scorer.__file__)),lock=sha(BASE/'lock.json'),scores=sha(BASE/'scores.json')))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_distances_for_faces_edges_and_vertices(self):
        tr = np.tile([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]],(20,1,1))
        points = [[.2,.2,.1],[.3,.3,0.],[.4,-.2,0.],[1.,1.,0.],[-3.,-4.,0.]]
        np.testing.assert_allclose(eye.distances(points,tr),[.1,0.,.2,2.**-.5,5.],atol=1.e-10)
        for bad in (tr[:19],tr*0.,tr*np.nan):
            with self.assertRaises(ValueError):
                eye.distances(points,bad)
        with self.assertRaises(ValueError):
            eye.project(np.array([.12,.12,-.12]))
        self.assertEqual(labels(np.full((2,2,3),.30))['unanimous'],'hit')
        x = np.full((2,2,3),.31)
        x[0,0,0] = .29
        self.assertEqual(labels(x)['unanimous'],'unknown')

    def test_unseen_entrance_repeat_or_reversed_camera(self):
        pair = self.rows[SLOTS[0]]['observation']['late']['images']
        missing = deepcopy(pair)
        del missing[0]['sides']['left']
        missing[0]['missing']['left'] = 'wall'
        reflection = deepcopy(self.station)
        reflection['cam_R'][0] = [-x for x in reflection['cam_R'][0]]
        for bad,cam in ((missing,self.station),(pair[:1]*2,self.station),(pair,reflection)):
            with self.assertRaises(ValueError):
                eye.world(bad,cam)
        out = proximity(missing,self.station,{'pose':[0.]*6,'denied':None},None)
        self.assertIsNone(out['denied'])
        self.assertEqual(set(out['pose']['votes'].values()),{'unknown'})
        rgb = np.zeros((*eye.SHAPE,3),np.uint8)
        z = np.full(eye.SHAPE,.13,np.float32)
        frame = (rgb,z,z>0.)
        a = read(HOME/trial.ID/'audit/scores.json')[SLOTS[0]]['observation']['control']['shots'][0]
        result = a['observation']['result']
        with self.assertRaises(ValueError):
            eye.observe(frame,result)
        blank = eye.observe(frame,dict(result,digest=eye.fingerprint(frame)))
        self.assertFalse(blank['sides'] or blank['authority'])
        self.assertEqual(set(blank['missing']),set(eye.SIDES))

    def test_every_projection_replays_without_material(self):
        model = source.run.first.reach.constants()[0]
        plans = read(HOME/cut.ID/'scores.json')
        obs = read(HOME/trial.ID/'audit/scores.json')
        for n,r in self.rows.items():
            for i,(k,ticks) in enumerate(TICKS.items()):
                a = r['observation'][k]
                old = obs[n]['observation']
                previous = old['control'] if i==0 else old['observed'][i-1]
                self.assertEqual([v['digest'] for v in a['images']],previous['geometry']['images'])
                self.assertEqual(a['ticks'],ticks)
                self.assertEqual(proximity(a['images'],self.station,plans[n]['input'][condition(k)]['poses'],model),
                                 a['results'])

    def test_timing_and_repeated_origins(self):
        s = self.summary
        self.assertEqual((s['images'],s['both'],s['origins'],s['native_checks']),(32,32,3,71))
        early,late = (s['stages'][k]['final']['unanimous'] for k in ('early','late'))
        self.assertEqual((early['miss'],early['false_alarm']),(1,4))
        self.assertEqual([late[k] for k in ('hit','clear','unknown','miss','false_alarm')],[4,8,1,0,0])
        corrupt = deepcopy(self.rows)
        corrupt[SLOTS[1]]['observation']['late']['results']['recorded']['votes']['contour'] = 'clear'
        with self.assertRaises(ValueError):
            scorer.summarize(corrupt,self.cfg)


if __name__=='__main__':
    unittest.main()
