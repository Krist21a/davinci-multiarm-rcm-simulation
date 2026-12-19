"""Distinguish unchanged width, unchanged tools and actual optical support."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import phase4_stationary_support_audit as audit
from phase4_stationary_support_audit import eye,read,sha,HOME


def example(a=0.,b=0.):
    pair = {k:dict(sides=[a,b],mm=a+b,state=eye.direction(a+b)) for k in eye.uncertainty.SOURCES}
    local = {k:dict(rows=[4,5,6,7],mm=0.,mad=.01,action='in_band') for k in eye.LOCAL}
    return pair,local,read(audit.PROTOCOL)['radii']


class StationarySupport(unittest.TestCase):
    def test_balanced_motion_is_not_stationary(self):
        ok = audit.assess(*example())
        self.assertTrue(ok['consistent']['joint'])
        self.assertEqual(ok['negative_controls'],8)
        for x in (-.60,.40):
            out = audit.assess(*example(x,-x))
            self.assertTrue(out['consistent']['width'])
            self.assertTrue(out['consistent']['local'])
            self.assertFalse(out['consistent']['joint'])
            self.assertFalse(out['authority'])
        self.assertFalse(audit.assess(*example(.1,.1))['consistent']['joint'])
        self.assertFalse(audit.assess(*example(0.,-.1))['consistent']['joint'])

    def test_both_local_reads_require_the_same_supported_rows(self):
        pair,local,radii = example()
        local['jaw_axis']['rows'] = [4,5,6]
        local['fraction_transverse']['rows'] = [5,6,7]
        v = eye.evidence(pair,local,radii)
        self.assertEqual(v['common'],[5,6])
        self.assertFalse(v['consistent']['local'])
        m = local['jaw_axis']
        for change in [dict(action='missing'),dict(action='overstretch_veto'),dict(mm=.2),
                       dict(mad=.16),dict(rows=[4,4,5,6]),dict(rows=[True,5,6]),dict(mad=float('nan'))]:
            self.assertFalse(eye.normal(dict(m,**change)))
        pair['wide_outline']['mm'] = .15
        with self.assertRaisesRegex(ValueError,'inconsistent motion'):
            eye.evidence(pair,local,radii)

    def test_grade_rejects_movement_hidden_by_constant_full_width(self):
        ok = audit.assess(*example())
        a = {k:dict(action='in_band') for k in ('left','right','full')}
        b = deepcopy(a)
        self.assertTrue(audit.validate(ok,a,b,[0.,0.])['reference'])
        self.assertFalse(audit.validate(ok,a,b,[.3,-.3])['reference'])
        b['right']['action'] = 'overstretch_veto'
        r = audit.validate(ok,a,b)
        self.assertFalse(r['reference'])
        self.assertEqual(audit.stats([r])['metrics']['joint']['false'],1)
