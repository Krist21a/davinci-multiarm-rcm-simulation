"""Post hoc measurement identity, image-ray fit and material-coordinate diagnostics."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_across_cut_rows as source
import phase4_reciprocal_chords_audit as rays
import phase4_surface_coordinates as coords
import phase4_site_change_audit as change
from phase4_across_cut_rows import HOME,ROOT,read,sha,END,PARK


class IdentityTests(unittest.TestCase):
    def test_sealed_inputs_and_aggregates(self):
        for m,pin in [(source,'9e727b784cc5f21c778040979a73d5e1c9e97595131ee633462bfd8ef6f022b3'),
                      (rays,'aba20a99e5f8fad243a2a925a94f52b88e62a9aa4e41fa63e693f30c18a6a1e5'),
                      (coords,'4bca964e4d320ea2a70b397afe97b8744359e1654588b564beaa1366b6eb5c41'),
                      (change,'9950d0b616c5dbf4851d6be0ced216f225cfbdc819c525540a4163e036a82219')]:
            p = HOME/m.ID
            s = read(p/'summary.json')
            cfg = read(p/'start.json')
            self.assertEqual(sha(p/'summary.json'),pin)
            self.assertEqual(sha(p/'lock.json'),s['lock'])
            self.assertEqual(sha(p/'scores.json'),s['scores'])
            self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
            for key,digest in cfg['inputs'].items():
                self.assertEqual(sha(ROOT/key),digest)
            rows = read(p/'scores.json')
            summary = m.summarize(rows,cfg['slots']) if m in (rays,change) else m.summarize(rows)
            self.assertEqual(summary,{k:s[k] for k in summary})
            self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])

    def test_outer_and_inner_terms_add_per_row(self):
        a = np.zeros((3,2,3))
        a[:,1,0] = .011
        b = a.copy()
        b[:,0,0] += .00003
        b[:,1,0] -= .00004
        q = source.segment(a,b)
        self.assertAlmostEqual(q['median_mm'],.07)
        np.testing.assert_allclose(q['outer_mm'],.03)
        np.testing.assert_allclose(q['inner_mm'],.04)
        np.testing.assert_allclose(source.segment(a,a+.01)['change_mm'],0.,atol=1.e-10)
        with self.assertRaises(ValueError):
            source.segment(a,a[:2])

    def test_keep_pre_cut_disagreement_and_missing_depth(self):
        records = read(HOME/source.ID/'scores.json')
        for batch in list(records.values())[2:]:
            x = list(batch.values())[-1]
            self.assertEqual(x['rows'],[5,6,7])
            self.assertFalse(x['original'])
            self.assertLess(x['actual'][END]['median_mm'],-.07)
            self.assertLess(abs(x['actual'][PARK]['median_mm']),.001)
            self.assertGreater(x['methods']['transport']['parts'][END]['median_mm'],.12)
            self.assertEqual(x['methods']['transport']['scores'][END]['action'],'in_band')
            self.assertTrue(x['recent']['accepted'])
        report = read(HOME/rays.ID/'summary.json')
        self.assertEqual(report['negative'],124)
        self.assertEqual(sum(x['n'] for x in report['groups'].values()),31)
        self.assertTrue(all(x['both']==x['before']['fits']==x['near']['fits']==0
                            for x in report['groups'].values()))

    def test_nearest_face_and_material_transport(self):
        a = np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]])
        p = np.vstack((a,2.*a))
        faces = np.array([[3,4,5],[0,1,2]])
        hit = coords.intersection(p,faces,[.25,.25,1.])
        self.assertEqual(hit['face'],[0,1,2])
        np.testing.assert_allclose(hit['weights'],[.5,.25,.25])
        self.assertIsNone(coords.intersection(p,faces,[-.25,.25,1.]))
        q = coords.displacement(hit,hit,p,p+[0.,0.,.001],{(0,1,2)},np.zeros(3))
        self.assertAlmostEqual(q['material_mm'],1.)
        self.assertAlmostEqual(q['selection_mm'],0.)
        self.assertNotIn('selection_mm',coords.displacement(hit,hit,p,p,set(),np.zeros(3)))

    def test_site_warning_never_grants_motion(self):
        a = np.full((3,2,3),.1)
        b = a.copy()
        b[0,1,0] += .0002
        v = change.eye.motion(a,b)
        self.assertTrue(v['stable'])
        self.assertFalse(v['every'] or v['authority'])
        b[1,1,0] += .0002
        self.assertFalse(change.eye.motion(a,b)['stable'])
        self.assertIsNone(change.eye.motion(a,b[:2]))
        b[1,0,2] = 0.
        self.assertIsNone(change.eye.motion(a,b))
        s = read(HOME/change.ID/'summary.json')
        self.assertEqual(s['pixels']['valid_face'],66)
        self.assertEqual(s['groups']['ordinary']['stable'],0)
        self.assertEqual(s['groups']['stopped']['stable'],2)
        self.assertEqual(s['groups']['stopped']['every'],1)
        self.assertEqual(s['groups']['post']['adverse'],8)
        self.assertEqual(s['groups']['post']['adverse_stable'],0)


if __name__=='__main__':
    unittest.main()
