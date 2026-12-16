"""Check independent surface reconstruction, ray depth, matched contacts and veto counts."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_foreground as study
from phase4_wide_foreground import read,sha,worker


class ForegroundAudit(unittest.TestCase):
    def test_sealed(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertFalse(report['authority'] or report['new_families'] or report['qualification'])
        self.assertEqual(sha(folder/'summary.json'),'229ad956280816f718f85558d7c56cd1b5d3c0b173cd231c9aecaace2ab93851')
        all_slots = list(report['slots'].values())
        self.assertEqual(sum(s['verified'] for s in all_slots),35)
        self.assertEqual(sum(s['vetoes'] for s in all_slots),534)
        self.assertEqual(sum(s['surface']['wall'] for s in all_slots),28)
        self.assertEqual(sum(s['unique'] for s in all_slots),35)
        for s in all_slots:
            self.assertEqual(s['verified_uses'],s['observations'])
        most = all_slots[0]['most_used']
        self.assertEqual(most['used'],200)
        self.assertEqual(most['kind'],'wall')
        self.assertEqual(most['xy'],[254,252])
        for issue in ('repeat','missing','depth','footprint'):
            bad = deepcopy(rows)
            pixels = bad[study.SLOTS[0]]['pixels']
            if issue=='repeat':
                pixels.append(pixels[0])
            elif issue=='missing':
                pixels.pop()
            elif issue=='depth':
                pixels[0]['depth_mm'] += .1
            else:
                pixels[0]['footprint']['wall'] -= 1
            with self.subTest(issue=issue),self.assertRaises(ValueError):
                study.summary(bad)

    def test_mesh(self):
        faces,counts = study.topology([])
        self.assertEqual(counts,[1196,144])
        self.assertEqual(len(faces),sum(counts))
        self.assertEqual((faces.min(),faces.max()),(0,671))
        losses = [(11,12),(11,36),(35,36),(35,60),(59,60),(59,84)]
        cut,counts = study.topology(losses)
        self.assertEqual(counts,[1184,156])
        for triangle in cut:
            points = set(triangle%study.N)
            self.assertFalse(any(set(pair)<=points for pair in losses))
        with self.assertRaises(ValueError):
            study.topology([losses[0],losses[0][::-1]])

    def test_ray(self):
        vertices = np.zeros((672,3))
        vertices[:,2] = 1.
        vertices[:3,:2] = [[-.01,-.01],[.01,-.01],[0.,.01]]
        vertices[336:339] = vertices[:3]*.5
        faces = np.array([[0,1,2],[336,337,338]])
        center = [255.5,255.5]
        self.assertEqual(study.cast(vertices,faces,[center,[0,0]]),[('negative',500.),('miss',None)])
        vertices[0,2] = -1.
        with self.assertRaises(ValueError):
            study.cast(vertices,faces,[center])


if __name__=='__main__':
    unittest.main()
