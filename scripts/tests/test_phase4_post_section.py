"""Post-closure optical diagnostics are not movement permissions."""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_post_section as section
from phase4_post_section import base,vision,HOME,read,sha,ROOT


class PostSectionTests(unittest.TestCase):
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

    def test_minimax_centres_belong_to_every_disc(self):
        p = np.array([[12.2,17.6],[14.05,17.3],[13.,15.9]])
        expected = []
        for q in product(range(8,20),range(11,23)):
            d = max(np.linalg.norm(x-q) for x in p)/vision.SCALE
            if d<=1.:
                expected.append((d,q))
        found = vision.grid(p)
        self.assertTrue(expected)
        self.assertEqual([q for _,q in found],[q for _,q in sorted(expected)])
        self.assertEqual(found,vision.grid(p[::-1]))
        self.assertEqual([],vision.grid([[0.,0.],[2*vision.SCALE+.00001,0.]]))

    def test_missing_current_inner_does_not_borrow_depth(self):
        p = np.array([.002,.008,.13])
        self.assertEqual([],vision.probes([], [p],[p+[.012,0,0]],np.zeros(3),[[np.zeros(2)]]))
        record = vision.aggregate([4,6,7],[[{}],[],[{}]])
        self.assertEqual([1,0,1],record['counts'])
        self.assertFalse(any(record[x] for x in ('complete','raw','paired','robust','authority')))

    def test_bounds_cover_every_combination(self):
        intervals = [(-.3,-.16),(-.1,-.03),(.02,.08),(.12,.32)]
        for k in (3,4):
            r = vision.extent(intervals[:k])
            vals = np.array(list(product(*(np.linspace(x,y,5) for x,y in intervals[:k]))))
            m = np.median(vals,axis=1)
            mad = np.median(abs(vals-m[:,None]),axis=1)
            self.assertAlmostEqual(r['low'],min(m))
            self.assertAlmostEqual(r['high'],max(m))
            self.assertLessEqual(max(mad),r['max_mad']+1.e-12)
        self.assertTrue(vision.extent([(-.02,.03)]*4)['inside'])
        self.assertFalse(vision.extent([(-.12,.121)]*4)['inside'])

    def test_discarding_longitudinal_change_can_hide_stretch(self):
        a = np.zeros((4,2,3))
        a[:,1,0] = .012
        b = a.copy()
        b[:,0,1] = [.0028,.002,.0024,.0018]
        r = section.components(a,b,[4,5,6,7])
        section.validate(r,[4,5,6,7])
        self.assertEqual(r['centre'],[6,5])
        self.assertEqual(r['spans']['chord']['action'],'overstretch_veto')
        self.assertEqual(r['spans']['section']['action'],'in_band')
        self.assertEqual(r['terms'][1],sum(r['terms']))
        self.assertEqual(r['terms'],section.components(-a,-b,[4,5,6,7])['terms'])
        r['terms'][0] += .001
        with self.assertRaises(ValueError):
            section.validate(r,[4,5,6,7])
        with self.assertRaises(ValueError):
            section.basis(dict(u=[1.,0.,0.],v=[1.,0.,0.]))

    def test_all_stations_and_secondary_vetoes_retained(self):
        data,s = self.records(base,section.PIN)
        self.assertEqual(s,dict(base.summarize(data),lock=s['lock'],scores=s['scores']))
        self.assertEqual([s[k] for k in ('images','unique','adverse')],[48,29,16])
        fixed = s['methods']['fixed']
        self.assertEqual([fixed['raw'][k] for k in ('n','false','with_aperture','false_joint','reserved_joint')],
                         [44,14,26,0,0])
        self.assertEqual(fixed['robust']['n'],0)
        self.assertFalse(s['screen'])
        group = next(iter(data.values()))
        first = next(iter(group.values()))
        aperture = next(iter(first.values()))['aperture']
        aperture['quiet'] = not aperture['quiet']
        with self.assertRaises(ValueError):
            base.summarize(data)

    def test_adding_nominal_controls_does_not_clear_symmetric_stretch(self):
        data,s = self.records(section,'34ca2660fb1c11207cf40ae8060cb26aded23f08d18834d153e84724411966a3')
        self.assertEqual(s,dict(section.summarize(data),lock=s['lock'],scores=s['scores']))
        all_cases = s['groups']['all']
        self.assertEqual([all_cases[k] for k in ('n','unique','geometries','valid')],[52,33,28,52])
        self.assertLess(all_cases['methods']['section']['mae'],all_cases['methods']['chord']['mae'])
        self.assertEqual(all_cases['methods']['section']['false'],12)
        self.assertEqual(s['groups']['symmetric']['methods']['section']['false'],2)
        data.pop(section.run.ID)
        with self.assertRaises(ValueError):
            section.summarize(data)
