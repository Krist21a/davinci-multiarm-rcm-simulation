"""Single exposure aperture and matched section change never certify topology or permit motion."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_terminal_growth as growth
import phase4_terminal_residual as residual
from phase4_terminal_growth import HOME,ROOT,sha,read,prior,eye


def optical(width,indices):
    bands = {}
    for k in eye.BANDS:
        rows = [dict(width=width,banks=[[i,5],[i,9]]) if k=='middle' and i in indices else None
                for i in range(7)]
        bands[k] = dict(rows=rows,summary=eye.support(rows))
    return dict(pitch=.88,bands=bands,extension=False,authority=False)


class TerminalEvidenceTests(unittest.TestCase):
    def records(self,module,pin):
        folder = HOME/module.ID
        summary = read(folder/'summary.json')
        self.assertEqual(sha(folder/'summary.json'),pin)
        self.assertEqual(summary['lock'],sha(folder/'lock.json'))
        self.assertEqual(summary['scores'],sha(folder/'scores.json'))
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        for path,digest in read(folder/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),digest)
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['independent_trials'])
        return read(folder/'scores.json'),summary

    def test_same_pixels_cannot_supply_a_majority(self):
        r = optical(1.,range(4))['bands']['middle']['rows']
        self.assertTrue(eye.support(r)['visible'])
        r[3]['banks'][0] = r[2]['banks'][0]
        self.assertFalse(eye.support(r)['visible'])

    def test_independent_widths_do_not_imply_four_matched_levels(self):
        a,b = optical(1.,range(5)),optical(1.3,range(2,7))
        m = growth.growth(a,b)
        self.assertTrue(m['difference'])
        self.assertEqual(m['common'],[2,3,4])
        self.assertIsNone(m['median'])
        self.assertFalse(m['robust'] or m['authority'])
        m = growth.growth(a,optical(1.3,range(1,7)))
        self.assertTrue(m['robust'])
        self.assertFalse(m['agreement'] or m['authority'])

    def test_sign_and_dispersion_are_both_checked(self):
        a,b = optical(1.,range(7)),optical(1.3,range(7))
        self.assertFalse(growth.growth(b,a)['robust'])
        rows = b['bands']['middle']['rows']
        for i in range(3):
            rows[i]['width'] -= .25
            rows[-i-1]['width'] += .25
        self.assertTrue(growth.growth(a,b)['difference'])
        self.assertFalse(growth.growth(a,b)['robust'])

    def test_opening_at_stationary_grasps_is_not_uniform_extension(self):
        x = np.zeros((4,24,3))
        x[:,:,0] = .001*np.arange(24)
        y = x.copy()
        y[:,11,0] -= .0003
        y[:,12,0] += .0003
        p = prior.split.partition(x,y,1,22)
        self.assertAlmostEqual(p['total_mm'],0.)
        self.assertAlmostEqual(p['terms_mm']['centre'],-.6)
        self.assertAlmostEqual(sum(p['terms_mm'].values()),0.)

    def test_sealed_exposures_and_gap_decomposition(self):
        data,s = self.records(prior,growth.PIN)
        self.assertEqual(s,dict(prior.summarize(data),lock=s['lock'],scores=s['scores']))
        self.assertEqual((s['images'],s['dropout']),(62,0))
        self.assertEqual(s['groups']['third']['positive'],0)
        self.assertEqual(s['groups']['fourth']['positive'],6)
        self.assertEqual(s['groups']['fixed_topology']['n'],24)
        cases = [v['change'] for group in data.values() for h in group.values()
                 for k,v in h.items() if k in prior.FINAL]
        self.assertEqual(len(cases),10)
        for c in cases:
            self.assertEqual(c['jaw_max_mm'],0.)
            for side in ('left','right'):
                value = c['physical'][side]
                self.assertLess(value['terms_mm']['centre'],value['total_mm'])
                self.assertLess(value['total_mm'],-.12)
            self.assertLess(abs(c['physical']['full']['total_mm']),.01)
        cases[0]['physical']['left']['terms_mm']['centre'] = 0.
        with self.assertRaises(ValueError):
            prior.summarize(data)

    def test_history_without_new_material_states_and_missing_negative(self):
        data,s = self.records(growth,'8f13baaed74681d7490cfd16703b11426bd6556d5173d51f65e3ca97b7717b3e')
        self.assertEqual(s,dict(growth.summarize(data),lock=s['lock'],scores=s['scores']))
        self.assertEqual(s['unpaired'],1)
        self.assertEqual(len(s['no_fourth_view']),1)
        self.assertFalse(s['no_fourth_view'][0]['exact'])
        sets = s['groups']
        self.assertEqual(sets['different_states']['fourth']['n'],0)
        self.assertEqual(sets['different_images']['fourth']['n'],62)
        test = sets['historical']
        self.assertEqual(test['fourth']['positive'],dict(single=30,difference=62,robust=59,agreement=30))
        self.assertEqual(test['fourth']['missing'],3)
        self.assertEqual(test['fourth']['states'],6)
        self.assertEqual(test['third']['n'],39)
        self.assertFalse(any(test['third']['positive'].values()))
        batch = next(iter(data[g] for g in growth.PINS))
        row = next(iter(next(iter(batch.values()))['pairs'].values()))
        row['result']['robust'] = not row['result']['robust']
        with self.assertRaises(ValueError):
            growth.summarize(data)

    def test_slit_growth_does_not_prove_the_last_link_is_cut(self):
        data,s = self.records(residual,'4f2b8c579ddbe7e84c0dff018f674b7aa3820148974909abade161d3e3e2a155')
        self.assertEqual(s,dict(residual.summarize(data),lock=s['lock'],scores=s['scores']))
        groups = s['groups']
        self.assertEqual([v['n'] for v in groups.values()],[27,2,19])
        self.assertEqual(groups['17']['recordings'],1)
        self.assertEqual(groups['17']['positive'],dict(single=0,difference=2,robust=2,agreement=0))
        self.assertEqual(groups['18']['positive'],dict(single=13,difference=19,robust=19,agreement=13))
        self.assertFalse(any(groups['14']['positive'].values()))
        trial = data['phase4_visual_chain_v10']['probe_0_0']
        for k in residual.FINAL:
            q = trial[k]
            self.assertEqual(q['edges']['prefix_rows'],8)
            self.assertFalse(q['exact'] or q['verified'] or q['result']['authority'])
            self.assertEqual(q['bands']['terminal']['n'],1)
            self.assertAlmostEqual(q['result']['median'],.26)
            self.assertAlmostEqual(q['result']['mad'],.01)
        trial['fourth_post']['edges']['newly_dead_edges'] = 18
        with self.assertRaises(ValueError):
            residual.summarize(data)

    def test_missing_return_does_not_become_an_extra_vote(self):
        data,s = self.records(residual,'4f2b8c579ddbe7e84c0dff018f674b7aa3820148974909abade161d3e3e2a155')
        trial = data['phase4_visual_chain_v7']['probe_0_0']
        self.assertIn('fourth_post',trial)
        self.assertNotIn('fourth_park',trial)
        trial['fourth_park'] = trial['fourth_post']
        with self.assertRaises(ValueError):
            residual.summarize(data)
