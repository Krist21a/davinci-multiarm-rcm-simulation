"""No motion. Audit displacement and sensitivity using independent frames and settings."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_position_transfer as study
from phase4_position_transfer import HOME, read, sha


class Distances(unittest.TestCase):
    def test_local_coordinates_use_the_measured_axes(self):
        R = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        p = np.array([.02,.51,-.03])
        np.testing.assert_allclose(study.displacement(p@R,R,.5),[.02,.01,-.03],atol=1.e-12)
        for axes in [np.ones((3,3)),R[:2],-R,R*.5,np.full((3,3),np.nan)]:
            with self.assertRaises(ValueError):
                study.displacement(p,axes,.5)
        for vector,setting in [(np.zeros((1,3)),.5),([0.,.50,np.nan],.5),(p,.43)]:
            with self.assertRaises(ValueError):
                study.displacement(vector,R,setting)

    def test_matched_position_is_outside_the_opposite_setting(self):
        nodes = np.zeros((14,24,3))
        nodes[8,11,1] = .00030
        nodes[9,12,1] = .00042
        reading = dict(material=dict(vector_mm=[0.,.362,0.],axes=np.eye(3)))
        row = study.compare(reading,np.zeros(3),nodes,np.eye(3),9,.36,.50)
        self.assertTrue(row['actual_match'] and row['visual_match'] and row['swap_ok'])
        self.assertAlmostEqual(row['actual_swapped_mm'],.14)
        self.assertAlmostEqual(row['swapped_mm'],.138)
        with self.assertRaises(ValueError):
            study.compare(reading,np.zeros(3),nodes,np.eye(3),9,.36,.36)
        with self.assertRaises(ValueError):
            study.compare(reading,np.zeros(3),nodes,np.eye(3),7,.36,.5)

    def test_wrong_visual_match_cannot_disappear_in_the_score(self):
        nodes = np.zeros((14,24,3))
        nodes[8,11,1] = nodes[9,12,1] = .0005
        reading = dict(material=dict(vector_mm=[0.,.36,0.],axes=np.eye(3)))
        row = study.compare(reading,np.zeros(3),nodes,np.eye(3),9,.50,.36)
        self.assertTrue(row['actual_match'])
        self.assertFalse(row['visual_match'] or row['swap_ok'])
        self.assertEqual(row['swapped_mm'],0.)

    def test_exact_boundary_is_not_a_match(self):
        row = dict(physical=[0.]*3,visual=[0.]*3)
        counts = study.sensitivity([row,{}])
        self.assertEqual(counts['0.025']['match'],6)
        self.assertEqual(counts['0.05']['reject'],6)
        self.assertEqual(counts['0.075']['excluded'],0)
        self.assertEqual(counts['0.1']['excluded'],6)
        self.assertTrue(all(x['missing']==6 for x in counts.values()))

    def test_fifty_micrometre_estimation_error_is_not_a_seating_certificate(self):
        row = dict(physical=[0.,0.,0.],visual=[.04,0.,0.])
        counts = study.sensitivity([row])
        self.assertEqual(counts['0.075']['false_match'],1)
        self.assertEqual(counts['0.025']['false_rejection'],1)
        self.assertEqual(counts['0.075']['bad_exclusion'],0)
        self.assertTrue(all(sum(c[k] for k in ('match','reject','false_match','false_rejection','missing'))==6
                            for c in counts.values()))


class Worker(unittest.TestCase):
    def test_no_open_measurement_on_closed_or_tracking_frames(self):
        for mode in ('tracking','measured'):
            record = dict(jaw='closed',mode=mode)
            with patch.object(study.optics.sequence,'observe',return_value=record), \
                    patch.object(study.optics.geometry,'observe',side_effect=AssertionError):
                self.assertEqual(study.optics.observe(None,{},({},0.)),record)

    def test_no_request_or_archive_fields_reach_the_open_estimator(self):
        inputs = object()
        distance = dict(tip_m=[0.,0.,.13])
        record = dict(jaw='open',mode='open',distance=distance)
        with patch.object(study.optics.sequence,'observe',return_value=record), \
                patch.object(study.optics.geometry,'observe',return_value={'station':3}) as est:
            result = study.optics.observe(inputs,{},({'fixed':True},.0))
            est.assert_called_once_with(inputs,distance,{'fixed':True},.0)
            self.assertEqual(result['material'],{'station':3})


class ArchivedTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = read(HOME/'summary.json')
        cls.scores = read(HOME/'scores.json')
        cls.rows = [x for records in cls.scores.values() for seq in records.values() for x in seq]

    def test_sources_and_sealed_results(self):
        summary = self.summary
        self.assertEqual(sha(HOME/'summary.json'),'9e50bcf90e23b241dcf0b9aaf5566f53ae5dbfceb8efa5121807de74950e989c')
        self.assertEqual(study.sources(),read(HOME/'start.json')['sources'])
        self.assertEqual(sha(HOME/'start.json'),read(HOME/'lock.json')['start'])
        for name in ('lock','scores'):
            self.assertEqual(sha(HOME/(name+'.json')),summary[name])
        self.assertEqual(list(self.scores),list(read(study.SPEC)['historical']))
        self.assertEqual(summary['digests'],960)
        self.assertEqual(summary['new_families'],0)
        self.assertFalse(any(summary[k] for k in ('online','closure_authority','qualification','passed')))

    def test_one_failed_entry_stays_in_the_denominator(self):
        self.assertEqual(len(self.rows),960)
        for name,items in self.scores.items():
            self.assertEqual(study.summarize(items),self.summary['archives'][name])
        failures = [(name,job,x) for name,g in self.scores.items() for job,seq in g.items()
                    for x in seq if not x['ok']]
        self.assertEqual(len(failures),1)
        name,job,x = failures[0]
        self.assertEqual((name,job,x['key']),('phase4_shear_probe_v1','family_002/probe_1_0','000_work'))
        self.assertGreater(x['errors_mm']['vector'],study.LIMIT)
        self.assertTrue(all(0.<=item['ms']<=200. and item['issue'] is None for item in self.rows))

    def test_both_terminal_settings_and_nearby_counterfactuals(self):
        views = [x for x in self.rows if x['role']=='open']
        self.assertEqual(len(views),384)
        self.assertEqual(study.sensitivity(views),self.summary['sensitivity'])
        self.assertEqual(self.summary['sensitivity']['0.05']['false_match'],632)
        final = [x for x in views if x['station']==9]
        self.assertEqual(len(final),96)
        self.assertTrue(all(x['actual_match'] and x['visual_match'] and x['geometry_ok'] for x in views))
        self.assertTrue(all(x['swap_ok'] and x['swapped_mm']>=study.LIMIT for x in final))
        for setting in (.36,.50):
            axial = [x['axial_mm'] for x in final if x['setting_mm']==setting]
            self.assertEqual(len(axial),48)
            self.assertTrue(all((d-.43)*(setting-.43)>0. for d in axial))


if __name__=='__main__':
    unittest.main()
