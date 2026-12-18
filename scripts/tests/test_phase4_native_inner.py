"""Optical-only native depth, independent direction vetoes and archived transfer evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_native_inner as native
import phase4_native_inner_transfer as transfer
from phase4_native_inner import optical,HOME,read,sha


class DirectContour(unittest.TestCase):
    def test_no_imputation_or_filled_missing_centres(self):
        rgb = np.full((100,100,3),[216,110,120],dtype=np.uint8)
        z = np.full((100,100),.120)
        k = np.array([915.,915.,49.,49.])
        hd = np.array([457.5,457.5,20.,20.])
        points = [[20.,20.],[21.,20.],None,[41.,24.]]
        z[49,51] = 0.
        result = optical.direct((rgb,z),points,hd,k)
        np.testing.assert_allclose(result[0],[0.,0.,.120],atol=1.e-9)
        self.assertFalse(result[1:].any())
        with self.assertRaises(ValueError):
            optical.direct((rgb,z),points[:-1],hd,k)
        with self.assertRaises(ValueError):
            optical.direct((rgb,z),[[float('nan'),20.]]+points[1:],hd,k)

    def test_direct_depth_cannot_replace_jaw_or_missing_outer(self):
        rgb = np.full((100,100,3),[216,110,120],dtype=np.uint8)
        k = np.array([915.,915.,49.,49.])
        z = np.full((100,100),.120)
        points = [[49.,y] for y in (36.,44.,52.,60.)]
        ref = np.zeros((4,4,3))
        ref[:,0,0],ref[:,0,2] = -.011,.120
        curr = ref.copy()
        curr[:,0,0] = -.010
        packet = dict(reference=ref.tolist(),current=curr.tolist(),jaw=dict(valid=True),jaw_mm=1.,corner_mm=1.)
        def observe(item):
            return optical.compare([(rgb,z)]*2,[points]*2,item,[[1.,0.,0.]]*2,k,k)
        original = deepcopy(packet)
        result = observe(packet)
        self.assertTrue(result['pull'])
        self.assertFalse(any(result['conflicts']))
        self.assertEqual(packet,original)
        self.assertFalse(observe(dict(packet,jaw_mm=-1.))['pull'])
        self.assertFalse(observe(dict(packet,jaw=None))['pull'])
        packet['current'][0][0] = packet['current'][1][0] = [0.]*3
        self.assertFalse(observe(packet)['pull'])

    def test_sealed_predictions_and_full_cohorts(self):
        for m,h in ((native,transfer.PIN),(transfer,'e6c80879dbb9ae5b3094876edc6b8635c7123d54a3515284298d6ab860492c7a')):
            p = HOME/m.ID
            rows = read(p/'scores.json')
            self.assertEqual(read(p/'start.json'),m.plan())
            self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
            self.assertEqual(sha(p/'summary.json'),h)
            self.assertEqual(read(p/'summary.json'),dict(m.summarize(rows),lock=sha(p/'lock.json'),
                                                         scores=sha(p/'scores.json')))
            self.assertFalse(m.summarize(rows)['authority'])
            with self.assertRaises(ValueError):
                m.summarize(dict(list(rows.items())[1:]))
        x = read(HOME/native.ID/'summary.json')
        self.assertEqual(x['additional'],[[native.exp.ID+'/'+native.SLOTS[3],'recovery_1']])
        self.assertEqual((x['exposures'],x['correct_retained'],x['conflicts']),(41,19,123))
        self.assertTrue(x['eligible'] and not x['wrong'])
        self.assertTrue(transfer.summarize(rows)['passed'])
        case = next(x for group in rows.values() for x in group.values())
        case['cases']['stock_only']['pull'] = True
        self.assertFalse(transfer.summarize(rows)['passed'])
