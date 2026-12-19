"""Directional visibility is distinct from right contact evidence and motion authority."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_parallax_paired_v1 as exp
from run_phase4_parallax_paired_v1 import HOME,read,sha,live
import phase4_ray_parallax as rays
import phase4_parallax_audit as audit

model = rays.original


class Parallax(unittest.TestCase):
    def verify(self,module,seal,summary):
        p = HOME/module.ID
        self.assertEqual(sha(p/'summary.json'),summary)
        self.assertEqual(sha(p/'lock.json'),seal)
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'images_lock.json')['predictions'],seal)
        self.assertEqual(read(p/'start.json'),module.plan())
        rows = read(p/'scores.json')
        report = module.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(report,scores=sha(p/'scores.json'),lock=seal,
                         measurements=sha(p/'images_lock.json')))
        self.assertFalse(report['authority'] or report['qualification'])
        return report,rows

    def test_complete_repeat_same_photographs(self):
        old,_ = self.verify(rays.parent,'a62df5fdb3726c0173a94e9fbb0af63c7dbaa3b1c9983b5bb0e1cd46a195abbf',
                            'dba7f5c69110f0cdd668420ba85bc0b29b550a6699b83248caf5f400c24e21b3')
        current,rows = self.verify(rays,'a0f6f1224044f8b4655da5c82b22f324b675b7b076296d2221b75bbc18955c30',
                                   '78831e1be8ec1e788a127250d94d3b8b0445d4a4a288f270493dfb5ebed26060')
        self.assertFalse(old['directional_screen'])
        self.assertEqual(old['groups']['away']['complete'],63)
        self.assertTrue(current['directional_screen'])
        away = current['groups']['away']
        self.assertEqual((away['images'],away['complete'],away['right']),(120,120,0))
        np.testing.assert_allclose(away['error_mm'],[.05,.125,.2])
        np.testing.assert_allclose(away['static_mm'],[1.6375,2.75,3.5])
        self.assertEqual(current['groups']['sweeps']['all_hidden'],128)
        self.assertEqual(current['groups']['field']['all_hidden'],20)
        rows[rays.KEYS[0]]['views'][0]['observed'][1] += .01
        with self.assertRaises(ValueError):
            rays.summarize(rows)

    def test_same_ray_depth_on_sloping_sheet(self):
        chart = model.lines([0.,0.,.1],[.8,0.,.6],[0.,1.,0.])
        source = .5*chart+np.array([.002,0.,0.])
        expected = .1/(1.-.75*source[...,0]/source[...,2])
        np.testing.assert_allclose(rays.eye.plane_depth(chart,source),expected)
        self.assertGreater(np.min(np.abs(expected-chart[...,2])),.002)
        with self.assertRaises(ValueError):
            rays.eye.plane_depth(chart,-source)
        chart[2,100,2] += .0001
        with self.assertRaises(ValueError):
            rays.eye.plane_depth(chart,source)

    def test_missing_depth_cannot_request_camera(self):
        axes = [[0.,0.,.1],[1.,0.,0.],[0.,1.,0.]]
        for value in (0.,.1,np.nan):
            z = np.full((960,1280),value,np.float32)
            with self.assertRaises(ValueError):
                live.optical.request(z,axes)

    def test_maximin_and_budget_include_return(self):
        p = dict(initial=[4.]*4,readings=[dict(edge=a) for a in ([4.1,5.,5.,5.],None,[4.2]*4,[4.2]*4)])
        self.assertEqual(model.ranked(p)['index'],2)
        self.assertEqual(len(list(model.grid(1))),72)
        at = live.camera.feedback.Exposure(17.7,354,0,5,live.HOME,True,True,2)
        for target in model.grid(1):
            route = model.excursion(target)
            self.assertEqual(route,[list(live.HOME),target,list(live.HOME)])
            live.step.check_change('optical',at,tuple(target),False)
            live.step.check_change('restore',replace(at,tick=355,epoch=1,ecm=tuple(target)),live.HOME,True)
        for target in (model.HOME,[4.26,0.,.08],[3.,1.,.081],[3.,-2.,.08],[np.nan,1.,.08]):
            with self.assertRaises(ValueError):
                model.excursion(target)
        with self.assertRaises(ValueError):
            live.step.check_change('optical',at,tuple(next(model.grid(1))),True)

    def test_registered_pair_reuses_seeds_only(self):
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertNotIn('seed_base',cfg)
        self.assertEqual(cfg['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(cfg['forecast'],sha(HOME/rays.ID/'summary.json'))
        self.assertEqual(live.script(),exp.previous.live.script())
        self.assertEqual(len(live.KEYS),4)

    def test_live_receipts_and_independent_scores(self):
        import phase4_parallax_return_audit as fix
        p = HOME/exp.ID
        batch,files = read(p/'registration.json'),read(p/'lock.json')
        self.assertEqual(files['registration.json'],sha(p/'registration.json'))
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        self.assertEqual(sha(p/'lock.json'),'7690fa01472a6a8ad5b58b86fd762f1c0d3cb5690bde103d0b17fd496bee2269')
        self.assertEqual(sha(p/'field/summary.json'),'e40ee57fd504f9ae8f2cb4ab9d9969d21c54713ed9b571090723cd18e214f020')
        for name in ('audit','chain','continuation','field'):
            self.assertEqual(read(p/name/'lock.json')['start'],sha(p/name/'start.json'))
        for name in ('phase4_parallax_trial.py','run_phase4_parallax_paired_v1.py'):
            key = 'scripts/task/'+name
            self.assertEqual(batch['acquisition_sources'][key],sha(exp.ROOT/key))
        for key in ('scripts/vision/phase4_parallax_request.py','scripts/analysis/phase4_parallax_audit.py'):
            self.assertEqual(batch['acquisition_sources'][key],sha(exp.ROOT/key))
        self.assertEqual(read(p/'field/start.json')['physical'],sha(p/'lock.json'))
        rows = read(p/'field/scores.json')
        r = fix.summarize(rows,batch)
        self.assertEqual(read(p/'field/summary.json'),dict(r,lock=sha(p/'field/lock.json'),
            physical=sha(p/'lock.json'),scores=sha(p/'field/scores.json'),
            scorer=sha(Path(fix.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertFalse(r['qualification'] or r['authority'] or r['active_recovery'] or r['complete_cuts'])
        self.assertEqual(r['closures'],[2]*4)
        self.assertEqual((r['observations'],r['off_axis']),(16,0))
        for row in rows.values():
            self.assertTrue(row['damage']['exact'] and row['support']['safe'])
            self.assertEqual(row['support']['steps'],356)
            self.assertEqual(row['damage']['lost'],10)
            self.assertEqual([s['tick'] for s in row['field']['shots']],[353,354,355,356])
            self.assertEqual(row['field']['prefix'],dict(images=27,identical=27,physical=True,matched=True))
            self.assertTrue(all(s['psm3']['footprint']['blocked']>0 and not s['psm3']['footprint']['possible']
                                for s in row['field']['shots']))
        self.assertEqual((r['matched'],r['verified']),(4,4))
        self.assertTrue(r['directional_screen'])
        self.assertEqual((r['moved']['right'],r['moved']['all_hidden']),(0,4))
        self.assertEqual(r['moved']['visible_columns'],{'19':4})
        self.assertEqual(r['returned']['visible_columns'],{'18':4})
        np.testing.assert_allclose(r['gain_mm'],[.475,.5875,.65])
        np.testing.assert_allclose(r['moved']['error_mm'],[.075,.10625,.125])
        self.assertEqual((r['timely_200_ms'],r['compute_200_ms'],r['process_200_ms']),(16,4,0))
        self.assertEqual(r['return_error_mm'],[0.]*3)
        self.assertEqual(sha(Path(fix.steering.__file__)),fix.PREVIOUS)
        a = rows[exp.SLOTS[0]]['field']['shots'][2]['observed']
        initial = a[0]
        a[0] -= 1.
        self.assertFalse(fix.summarize(rows,batch)['directional_screen'])
        a[0] = initial
        rows[exp.SLOTS[0]]['field']['decision']['result']['route'][1][0] -= .01
        with self.assertRaises(ValueError):
            fix.summarize(rows,batch)


if __name__=='__main__':
    unittest.main()
