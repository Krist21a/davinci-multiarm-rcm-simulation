"""Validate the detached mesh contacts separately from motion and camera timing."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_ecm_interference as trial
from phase4_ecm_interference import HOME,read,sha,study


class RigidContacts(unittest.TestCase):
    folder = HOME/trial.ID

    def test_source_and_score(self):
        plan,lock,scores,report = (read(self.folder/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(self.folder/'summary.json'),'29513d0b36b944333a37b208d871925960a92a25d99a729805a317bcde3881a6')
        self.assertEqual(sha(self.folder/'lock.json'),report['lock'])
        self.assertEqual(sha(self.folder/'scores.json'),report['scores'])
        for key in ('start','frames'):
            self.assertEqual(sha(self.folder/(key+'.json')),lock[key])
        self.assertEqual(plan['parent'],sha(trial.BASE/'summary.json'))
        self.assertEqual(plan['cases'],list(trial.CASES))
        self.assertEqual(plan['kernel'],sha256(trial.script().encode()).hexdigest())
        for key,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/key),pin,key)
        self.assertEqual(dict(trial.summary(scores),lock=report['lock'],scores=report['scores']),report)
        self.assertTrue(report['passed'])
        self.assertFalse(report['qualification'] or report['authority'] or report['new_families'])
        self.assertEqual(report['pairs'],779)

    def test_reconstruct_all_placements(self):
        frames = read(self.folder/'frames.json')
        catalog,edges = study.catalog()
        corners = study.topology()[0]
        ids = {c['name']:i for i,c in enumerate(catalog)}
        scores = read(self.folder/'scores.json')
        for x,y in edges:
            boxes = corners[[ids[x],ids[y]]]
            shapes = frames[x],frames[y]
            rows = trial.poses(*shapes,boxes)
            for index,(pair,result) in enumerate(zip(rows,scores[x+'/'+y],strict=True)):
                m = np.asarray(pair).reshape(2,3,4)
                self.assertTrue(np.allclose(np.linalg.det(m[:,:,:3]),1.,rtol=0.,atol=1.e-10))
                world = boxes@m[:,:,:3].transpose(0,2,1)+m[:,:,3][:,None,:]
                lo,hi = world.min(axis=1),world.max(axis=1)
                gap = np.maximum(lo[1]-hi[0],lo[0]-hi[1]).max()
                if index<2:
                    for k,f in enumerate(shapes):
                        np.testing.assert_allclose(m[k]@np.r_[f['centre'],1.],np.zeros(3),atol=1.e-10)
                    normals = [m[k,:,:3]@np.array(f['basis'])[:,2] for k,f in enumerate(shapes)]
                    self.assertAlmostEqual(float(normals[0]@normals[1]),0.,places=10)
                    self.assertLessEqual(gap,0.)
                else:
                    self.assertAlmostEqual(gap,(.0001,.0012)[index-2],places=10)
                keep = int(gap<=2*study.geometry.PAD or 'Patient_Skin' in (x,y))
                self.assertEqual(result,[int(index<2),int(index<2),keep])

    def test_failure_modes(self):
        scores = read(self.folder/'scores.json')
        key = next(k for k in scores if 'Patient_Skin' not in k)
        for idx,bad in ((0,[1,0,1]),(1,[0,0,1]),(2,[0,0,0]),(3,[0,1,1])):
            changed = deepcopy(scores)
            changed[key][idx] = bad
            self.assertFalse(trial.summary(changed)['passed'])
        changed = deepcopy(scores)
        changed[next(k for k in scores if 'Patient_Skin' in k)][3][2] = 0
        with self.assertRaises(ValueError):
            trial.summary(changed)
        scores.pop(key)
        with self.assertRaises(ValueError):
            trial.summary(scores)

    def test_frame_selection(self):
        packet = dict(v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,2,0]],dtype='<f8').tobytes(),
                      i=np.array([[0,1,2],[0,1,3]],dtype='<i4').tobytes())
        f = trial.frame(packet)
        self.assertEqual(f['face'],1)
        np.testing.assert_allclose(f['basis'],np.eye(3))
        with self.assertRaises(ValueError):
            trial.frame(dict(packet,v=bytes(len(packet['v']))))


if __name__=='__main__':
    unittest.main()
