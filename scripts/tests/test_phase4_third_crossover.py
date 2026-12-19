"""Checks on ordering, timing, optical refusals and evidence for the post-third crossover."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import run_phase4_third_crossover_v1 as run
import phase4_third_crossover_audit as audit
from phase4_third_crossover_audit import HOME,read,sha,eye,base,KEY
from run_phase4_third_crossover_v1 import fixture,crossover


class ThirdCrossover(unittest.TestCase):
    def test_paired_assignment_and_no_parent_modification(self):
        self.assertEqual(sha(run.SPEC),run.PIN)
        cfg = read(run.SPEC)
        self.assertEqual(cfg['orders'],list(reversed(fixture.ORDERS)))
        self.assertEqual(cfg['orders'],list(audit.ORDERS))
        self.assertFalse(cfg['qualification'] or cfg['authority'] or cfg['independent_trials'])
        self.assertEqual(cfg['physical'],sha(HOME/run.reference.ID/'lock.json'))
        self.assertEqual(cfg['summary'],sha(HOME/run.reference.ID/'fixture/summary.json'))
        parent = fixture.ORDERS
        root = HOME/'unused_optical_test'
        out = root/run.ID
        def worker(dest,lua,port,jobs):
            self.assertEqual((dest,lua),(out,out/'combined.lua'))
            self.assertIs(fixture.lens.Trial,crossover.Trial)
            self.assertIs(fixture.base.World,fixture.World)
            self.assertEqual(fixture.ORDERS,audit.ORDERS)
            for order,signs in zip(fixture.ORDERS,audit.SIGNS,strict=True):
                np.testing.assert_allclose(fixture.distances(order,6),np.asarray(signs)*.00015)
        with (patch.object(run.live,'worker',worker),
              patch.multiple(run,DATA=root,OUT=out,LUA=out/'combined.lua')):
            run.worker(24780,[])
        self.assertIs(fixture.ORDERS,parent)
        self.assertIsNot(fixture.lens.Trial,crossover.Trial)
        self.assertEqual(run.live.install,fixture.lens.install)
        self.assertIsNot(run.live.install,crossover.install)
        self.assertNotEqual(run.OUT,run.reference.OUT)
        self.assertEqual(base.ORDERS,parent)
        with audit.crossover():
            self.assertEqual(base.SIGNS,audit.SIGNS)
            self.assertEqual(base.ORDERS,audit.ORDERS)
        self.assertEqual(base.ORDERS,parent)

    def test_no_view_reuse_or_misalignment(self):
        mat = np.eye(3,4).ravel().tolist()
        pair = dict(sensor=5,render_targets=dict(wide=6))
        p = dict(sensor=5,parent=5,target=6,stamp=10.,layer=0,explicit=1,size=[1280,960],
                 angle=np.deg2rad(70.),near=.002,far=.30,head=mat,matrix=mat.copy())
        crossover.validate(p,pair,10.)
        for key,value in dict(sensor=4,parent=6,target=5,stamp=9.,layer=1,explicit=0,size=[512,512],
                              angle=.55,near=.01,far=.4,matrix=[0.]*12).items():
            with self.subTest(key=key),self.assertRaises(ValueError):
                crossover.validate(dict(p,**{key:value}),pair,10.)

    def test_motion_only_marks_normals_for_review(self):
        frames = {KEY:dict(methods={a:dict(action=a) for a in
            ('in_band','would_pull','overstretch_veto','missing','dispersion')})}
        before = deepcopy(frames)
        for left in ('quiet','inward','unresolved','outward'):
            for right in ('quiet','inward','unresolved','outward'):
                pair = dict(result={s:dict(agreement=dict(state=v))
                            for s,v in zip(('left','right'),(left,right),strict=True)})
                self.assertEqual(audit.abstentions(frames,pair),
                                 ['in_band'] if 'outward' in (left,right) else [])
        self.assertEqual(before,frames)

    def test_common_park_error_cancels_only_in_differences(self):
        def record(x,truth):
            def view(v,ref):
                return dict(reference=dict(mm=ref),methods={k:dict(mm=v) for k in eye.METHODS})
            return dict(order='hold',views={'third_park':view(-.05,-.1),KEY:view(x,truth)})
        a,b = record(-.2,-.3),record(-.1,-.15)
        row = audit.comparison(a,b)
        self.assertAlmostEqual(row['reference_mm'],.15)
        for v in row['effects'].values():
            self.assertAlmostEqual(v['previous']['initial_mm'],.05)
            self.assertAlmostEqual(v['previous']['final_mm'],.1)
            self.assertAlmostEqual(v['previous']['change_error_mm'],.05)
            self.assertAlmostEqual(v['contrast_error_mm'],-.05)
        b['views'][KEY]['methods']['jaw_axis']['mm'] = None
        self.assertIsNone(audit.comparison(a,b)['effects']['jaw_axis']['contrast_error_mm'])

    def test_paired_crossover_records(self):
        p = HOME/run.ID
        q = p/'fixture'
        self.assertEqual(sha(p/'lock.json'),'d1971d9ec3eddbd0103413705c9bab578ff2b88bdc5e85dde34e9c7c6bb8ab5d')
        self.assertEqual(sha(q/'lock.json'),'b1cd8b2a0af8af360689936f43454c92a0e2101a40cd1684fe49f96a41de9287')
        self.assertEqual(sha(q/'summary.json'),'0d43596af1c4249abc36f5171eaf872d2a88577f51448d103e0909d993e486c9')
        self.assertEqual(read(p/'lock.json')['registration.json'],sha(p/'registration.json'))
        self.assertEqual(read(p/'registration.json')['binding']['third_crossover'],read(run.SPEC))
        cfg = read(q/'start.json')
        self.assertEqual(cfg['orders'],list(audit.ORDERS))
        self.assertEqual(cfg['parent'],sha(HOME/run.reference.ID/'lock.json'))
        self.assertEqual(cfg['physical'],sha(p/'lock.json'))
        self.assertEqual(read(q/'lock.json')['start'],sha(q/'start.json'))
        for key,pin in cfg['inputs'].items():
            self.assertEqual(sha(run.ROOT/key),pin)
        rows = read(q/'scores.json')
        totals = audit.summarize(rows)
        self.assertEqual(dict(totals,physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),
                              scores=sha(q/'scores.json')),read(q/'summary.json'))
        self.assertTrue(totals['crossover_passed'])
        self.assertEqual((totals['attempts'],totals['exchanged'],totals['paired']),(4,4,4))
        self.assertEqual((totals['closures'],totals['steps'],totals['samples']),(12,1900,48))
        self.assertEqual((totals['wide']['frames'],totals['wide']['negative_controls']),(8,8))
        self.assertFalse(totals['authority'] or totals['independent_trials'] or
                         totals['autonomous_completions'] or totals['qualification'])
        for v in rows.values():
            self.assertTrue(all(v['pair']['replayed'].values()))
            self.assertTrue(all(v['exchange'].values()))
            self.assertEqual(v['pair']['images'],44)
            self.assertEqual(len(v['physical']['edges']),14)
        x = rows[audit.SLOTS[0]]
        x['exchange']['nodes'] = False
        self.assertFalse(audit.summarize(rows)['crossover_passed'])
        x['exchange']['nodes'] = True
        x['wide']['shots'][1]['paired'] = x['wide']['shots'][0]['paired']
        with self.assertRaisesRegex(ValueError,'invalid crossover'):
            audit.summarize(rows)
