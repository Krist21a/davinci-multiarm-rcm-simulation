"""Keep the projected qualification distinct from online cutting and independent acceptance."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import verify_phase4_projected_v3 as result


class Qualified(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = result.offline()

    def test_per_guide_and_uncertainty(self):
        self.assertFalse(self.r['online'])
        for band,expected in zip(self.r['bands'],(96,100,99,100),strict=True):
            self.assertEqual(band['distinct_families'],dict(PARTIAL=300,FULL=100))
            self.assertEqual(band['misses'],0)
            self.assertAlmostEqual(band['conditional_upper_95'],1.-.05**(1./300))
            self.assertLessEqual(band['all']['worst_ms'],200.)
            self.assertEqual(band['matched']['confusion']['PARTIAL']['n'],100)
            self.assertEqual(band['matched']['confusion']['FULL']['n'],100)
            confusion = band['all']['confusion']
            self.assertEqual(confusion['PARTIAL']['head'],dict(clean=0,partial=300,unknown=0))
            self.assertEqual(confusion['PARTIAL']['target'],0)
            self.assertEqual(confusion['FULL']['head']['clean'],100)
            self.assertEqual(confusion['FULL']['target'],expected)

    def test_progress_is_a_separate_necessary_condition(self):
        abstentions = []
        for row in self.r['cases']:
            self.assertEqual(row['candidate'],row['terminal'] == 'TARGET_CANDIDATE')
            if row['actual'] == 'FULL':
                lo,hi = row['bounds_mm']
                self.assertEqual(row['head'],'clean')
                if row['candidate']:
                    self.assertTrue(8.5 < lo <= 9. <= hi < 10.5 and hi-lo <= .50)
                else:
                    self.assertEqual(row['terminal'],'UNKNOWN')
                    self.assertGreater(lo,9.)
                    abstentions.append(row['family'])
        self.assertEqual(sorted(abstentions),[46,195,212,267,273])

    def test_support_and_all_five_reads(self):
        mech = self.r['mechanical']
        self.assertEqual(mech['support_steps'],1600*672)
        self.assertEqual(mech['wall_correct'],mech['wall_calls'])
        self.assertEqual(mech['wall_calls'],8000)
        self.assertEqual(mech['worst_review_ms'],max(c['worst_ms'] for c in self.r['cases']))
        for field,bound in (('retained',3),('min_deep_nodes',2),('min_deepest_mm',2.5),('transport_mm',.16)):
            for arm in ('psm1','psm3'):
                self.assertGreaterEqual(mech['minima'][field][arm],bound)

    def test_independent_reconstruction_is_bound_to_the_published_summary(self):
        audit = result.read(result.HOME/'reconciliation.json')
        self.assertEqual(audit['receipt'],result.RECEIPT)
        self.assertEqual(audit['schedule'],result.PIN)
        self.assertEqual(audit['verifier'],result.sha(Path(result.__file__)))
        self.assertEqual(audit['rebuild'],result.sha(Path(result.original.__file__)))
        self.assertEqual(audit['archives'],2*audit['families'])
        self.assertEqual(audit['reviews'],5*audit['episodes'])
        self.assertEqual(audit['bound_probabilities'],8*audit['episodes'])
        self.assertEqual(audit['status'],self.r['status'])
        self.assertTrue(audit['qualification'])
        self.assertFalse(audit['online'] or audit['motion_authority'])


    def test_gate_requires_completed_audit_and_unchanged_schedule(self):
        events = [dict(part='qualification',time_ns=i,action=action,phase=phase,schedule=result.PIN)
                  for i,(action,phase) in enumerate((a,p) for a in ('verify','acquire','predict','audit')
                                                  for p in ('started','finished'))]
        events.append(dict(part='qualification',time_ns=8,action='gate',phase='finished',receipt=result.RECEIPT))
        result.verify_events(events)
        for change in (lambda e:e.pop(),lambda e:e.pop(6),lambda e:e[5].update(phase='error'),
                       lambda e:e[3].update(schedule='old'),lambda e:e[4].update(time_ns=3),
                       lambda e:e[-1].update(receipt='unverified')):
            damaged = deepcopy(events)
            change(damaged)
            with self.assertRaises(ValueError):
                result.verify_events(damaged)


if __name__ == '__main__':
    unittest.main()
