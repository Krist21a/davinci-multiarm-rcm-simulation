"""Closed blade localization and sealed replay, including negative controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_current_surface as plane
import phase4_curved_surface as curved
import phase4_current_surface_replay as first
import phase4_visible_surface_replay as camera
import phase4_closed_pair_replay as calibrated
import phase4_dual_front_replay as both
from phase4_current_surface_replay import HOME,read,sha


class SurfaceFit(unittest.TestCase):
    def test_wall_interface_and_occlusion(self):
        width,along = np.meshgrid(np.arange(-13,16),np.arange(60,-1,-1))
        skin = along<40
        wall = (along>=40)&(along<50)
        level,uncertainty,n = plane.boundary(skin,wall,width,along,1.,0.)
        self.assertAlmostEqual(level,39.5)
        self.assertLess(uncertainty,1.e-9)
        self.assertGreaterEqual(n,14)
        for incomplete in (wall & (width>0),wall & (abs(width)>4),np.zeros_like(wall)):
            with self.assertRaises(ValueError):
                plane.boundary(skin,incomplete,width,along,1.,0.)

    def test_inverse_depth_and_invalid_support(self):
        width,along = np.meshgrid(np.arange(-40,41),np.arange(-35,-1))
        width,along = width.ravel(),along.ravel()
        depth = 1./(1./.134+.00008*width+.007*along+.000024*along**2)
        out,slope,residual,leverage = curved.curve(width,along,depth)
        self.assertAlmostEqual(out,.134,places=11)
        self.assertAlmostEqual(slope,-.007*.134**2,places=11)
        self.assertLess(residual,1.e-10)
        self.assertGreater(leverage,0)
        for wrong in (np.zeros_like(depth),depth+np.nan,np.ones_like(depth)*.134,depth[::-1]):
            with self.assertRaises(ValueError):
                curved.curve(width,along,wrong)
        with self.assertRaises(ValueError):
            curved.curve(width,np.zeros_like(along),depth)

    def test_same_exposure_and_axial_displacement(self):
        v = np.array([0.,0.,1.])
        tip = np.array([.01,.02,.125])
        o = dict(prefix=7,tip=tip,front=tip+.00075*v,v=v,digest='exposure')
        measurement = dict(digest='exposure',delta_mm=.08)
        revised = calibrated.optical.correct(o,measurement,.04,tip)
        self.assertTrue(np.allclose(revised['tip'],tip-.00004*v))
        for mm in (.15,.25,.35):
            after = calibrated.optical.correct(dict(o,front=o['front']-.001*mm*v),measurement,.04,tip)
            self.assertTrue(np.allclose(after['tip'],revised['tip']))
            self.assertAlmostEqual(float((revised['front']-after['front'])@v)*1000,mm)
        for bad in (dict(measurement,digest='stale'),dict(measurement,error='no depth'),
                    dict(measurement,delta_mm=np.nan),dict(measurement,delta_mm=.5)):
            with self.assertRaises(ValueError):
                calibrated.optical.correct(o,bad,.04,tip)
        with self.assertRaises(ValueError):
            calibrated.optical.correct(o,measurement,.04,tip+.0005*v)


class SealedLocalization(unittest.TestCase):
    def test_complete_sequence(self):
        studies = ((first,'f3d485e2a932215a2a3e8123dd6faf922bb3733853460cb43f1bbc17bd9f0b1a',16,19),
                   (camera,'fa20376cce6c379935a83e0062835dccc5ed2337d6b46d60741d2f4efbb426ec',0,17),
                   (calibrated,'ed0ce37d3d42af060ca92f9582469ff9205e6649a1ab4f37ac21577c28c51b51',1,19),
                   (both,'3f2139c3fbe97b08a15b8768e244f2e7a2d6da4e21cb972a92a19654b1da9c22',0,19))
        for step,pin,misses,accepted in studies:
            with self.subTest(study=step.ID):
                folder = HOME/step.ID
                self.assertEqual(sha(folder/'summary.json'),pin)
                self.assertEqual(read(folder/'start.json'),step.registration())
                self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
                scores = read(folder/'scores.json')
                report = step.summarize(scores)
                self.assertEqual(read(folder/'summary.json'),dict(report,scores=sha(folder/'scores.json'),
                                 lock=sha(folder/'lock.json')))
                self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
                self.assertEqual(report['passed'],step is both)
                groups = list(report['groups'].values())
                self.assertEqual(sum(g['frames'] for g in groups),38)
                self.assertEqual(sum(g['outside'] for g in groups),51)
                self.assertEqual(sum(g['counts']['surface']['false_accepts'] for g in groups),misses)
                self.assertEqual(sum(g['counts']['surface']['accepted'] for g in groups),accepted)
                self.assertEqual(sum(g['counts']['paired']['added'] for g in groups),17)

    def test_unchanged_holdings_and_negatives(self):
        rows = read(HOME/both.ID/'scores.json')
        fit = read(HOME/both.ID/'fit.json')
        used = set()
        for name,calibration in fit.items():
            values = calibration['examples'].values()
            self.assertEqual(len(values),8)
            self.assertAlmostEqual(float(np.mean([v['error_mm'] for v in values])),calibration['bias_mm'])
            used.update(v['digest'] for v in values)
        self.assertEqual(len(used),16)
        self.assertFalse(used.intersection(s['digest'] for r in rows.values() for s in r.get('shots',[])))
        self.assertEqual(both.summarize(rows)['bias']['surface'],2)
        for key in rows:
            if rows[key]:
                break
        bad = deepcopy(rows)
        bad[key]['tests'][0]['raw'] = not bad[key]['tests'][0]['raw']
        with self.assertRaises(ValueError):
            both.summarize(bad)
        bad = deepcopy(rows)
        bad[key]['shots'][0]['actual_mm'] += .15
        with self.assertRaises(ValueError):
            both.summarize(bad)
        with self.assertRaises(ValueError):
            both.summarize(dict(list(rows.items())[1:]))
