"""Checks on closed support occlusion without reading the external trajectories."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_jaw_cone_audit as study
from phase4_jaw_cone_audit import ALL,ROOT,HOME,read,sha,cad,live

P = HOME/study.ID
PIN = '1c896cda5b33bf52c24ac36d860ff958ab3939402c69e60d6868f629528d390a'


class JawConeTests(unittest.TestCase):
    def test_both_windings_and_clipping(self):
        verts = np.array([[-.1,-.1,.5],[.1,-.1,.5],[.1,.1,.5],[-.1,.1,.5]])
        f = verts[[[0,1,2],[0,2,3]]]
        centre = np.array([0.,0.,1.])
        origins = np.array([centre,[.04,0.,1.],[-.04,0.,1.]])
        def inspect(x):
            return cad.cone(x,np.zeros(3),centre,.05,origins)
        for tris in (f,f[:,::-1,:]):
            hit = inspect(tris)
            self.assertTrue(hit['excluded'])
            self.assertEqual(hit['blocked'],7)
            self.assertAlmostEqual(cad.first_hit(tris,np.zeros(3),centre),.5)
        self.assertEqual(inspect(f+[0.,0.,1.])['blocked'],0)
        self.assertEqual(inspect(f-[0.,0.,1.])['blocked'],0)
        partial = inspect(f+[.09,0.,0.])
        self.assertFalse(partial['excluded'])
        self.assertEqual(partial['blocked'],3)
        with self.assertRaises(ValueError):
            cad.cone(f,np.zeros(3),centre,.03,origins)

    def test_same_rows_and_same_poses(self):
        first = [[dict(excluded=False,blocked=ALL^1),dict(excluded=False,blocked=ALL^2)] for i in range(4)]
        r = study.available(first,first)['paired']
        self.assertEqual((r['either'],r['one_pose'],r['home']),(4,0,0))
        last = deepcopy(first)
        last[0][1] = dict(excluded=True,blocked=ALL)
        self.assertEqual(study.available(first,last)['paired']['bound'],3)
        last[1][0]['excluded'] = True
        with self.assertRaises(ValueError):
            study.available(first,last)

    def test_cad_and_archives(self):
        cfg = read(P/'start.json')
        x = read(P/'scores.json')
        self.assertEqual(sha(P/'summary.json'),PIN)
        self.assertEqual(cfg['prior'],sha(HOME/study.cohort.ID/'summary.json'))
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(len(x['design']['views']),73)
        h = sha256((json.dumps(x['design'],allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        result = study.summarize(x['records'],x['design'])
        self.assertEqual(read(P/'summary.json'),dict(result,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')))
        self.assertFalse(result['authority'] or result['qualification'] or result['independent_trials'])
        groups = result['results']
        self.assertEqual(sum(b['images'] for b in groups.values()),143)
        self.assertLess(max(b['contacts_max_mm'] for b in groups.values()),.00001)
        self.assertEqual(groups[live.ID]['coverage']['1']['maximum'],[1,0,0])
        self.assertEqual(groups[live.ID]['coverage']['3']['readable']['paired']['bound'],0)
        self.assertEqual(groups[live.ID]['coverage']['4']['readable']['paired']['home'],15)

    def test_distinguish_nearer_obstructions(self):
        rows = read(P/'scores.json')['records']
        totals = [0,0]
        for group in rows.values():
            for slot in group.values():
                for x in slot:
                    for photo in x['photos']:
                        for j,p in enumerate(photo):
                            if not p['in_front']:
                                continue
                            total = int(j>=4)
                            totals[total] += 1
                            if total:
                                self.assertLess(p['actual_mm'],p['cad_mm']-38.)
                            else:
                                self.assertTrue(p['metal'])
                                self.assertLess(abs(p['actual_mm']-p['cad_mm']),3.)
        self.assertEqual(totals,[418,570])
