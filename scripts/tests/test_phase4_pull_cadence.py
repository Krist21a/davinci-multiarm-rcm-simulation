"""Timing contrasts must preserve the actual optical observation sequence and every stop."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','tests','analysis','vision','learn','build')]
import phase4_pull_cadence as study
from phase4_pull_cadence import read,sha,HOME


class PullCadence(unittest.TestCase):
    def test_matched_time_and_no_unexecuted_third_request(self):
        for case in study.schedule().values():
            tcp = np.zeros((case['steps'][-1],2,3,4))
            for t in case['starts']:
                for offset in (0,2,4):
                    tcp[t+offset:,:,0,3] += np.array([-.00005,.00005])
            for k in study.MODES:
                x,idx = study.sequence(tcp,case,k)
                self.assertEqual(len(idx),len(case['steps']))
                self.assertTrue(np.array_equal(x[:61],tcp[353:414]))
                self.assertTrue(np.array_equal(x[np.array(idx)-1],tcp[np.array(case['steps'])-1]))
                self.assertLessEqual(np.abs(np.diff(x[:,:,0,3],axis=0)).max(),.00005+1.e-15)
                self.assertTrue((np.diff(x[:,0,0,3])<=0).all())
                self.assertTrue((np.diff(x[:,1,0,3])>=0).all())
                self.assertLessEqual(len(x),164)
                if k!='original':
                    self.assertEqual(len(x),case['steps'][-1]-353+2*len(case['starts']))
                if k=='left_lead':
                    self.assertLess(x[61,0,0,3],0.)
                    self.assertEqual(x[61,1,0,3],0.)
                if k=='right_lead':
                    self.assertEqual(x[61,0,0,3],0.)
                    self.assertGreater(x[61,1,0,3],0.)
            tcp[415,0,0,3] += .00001
            with self.assertRaisesRegex(ValueError,'two-tick'):
                study.sequence(tcp,case,'uniform')

    def test_alarm_contact_and_span_class_are_separate(self):
        case = dict(alarms=[],min_deep=[2,2],min_kept=[7,5],
                    observed=[dict(rms_mm=[1.,1.,1.],spans={s:dict(action='in_band')
                             for s in study.STATIONS}) for _ in range(4)])
        trial = deepcopy(case)
        trial['observed'][3]['rms_mm'] = [.2,1.,1.]
        trial['observed'][2]['rms_mm'] = [.7,1.,1.]
        result = study.compare(trial,case)
        self.assertTrue(all(result[k] for k in ('complete','retained','less_after_two','less_after_three',
                                                 'other_not_worse')))
        trial['min_kept'][0] -= 1
        trial['observed'][2]['spans']['right']['action'] = 'would_pull'
        trial['observed'][3]['rms_mm'][2] = 1.01
        result = study.compare(trial,case)
        self.assertFalse(result['retained'] or result['other_not_worse'])
        self.assertEqual(result['changed'],[[2,'right']])
        trial['alarms'] = ['psm1:slip']
        self.assertFalse(study.compare(trial,case)['complete'])
        trial['observed'].pop()
        self.assertFalse(study.compare(trial,case)['less_after_three'])

    def test_rebuild_and_guard_against_missing_conditions(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'start.json'),'9e63b16b21b1d8da17bcb4a2443c510c8233c136c561c82d3a97dc3a395f98ef')
        self.assertEqual(sha(p/'lock.json'),'340095663e4ec487c2309f9292b5c08f5549da64d7c096611e9fe0a766597e12')
        self.assertEqual(sha(p/'summary.json'),'00365d0334945e8adc01b2ba06c23732fcf86e3baaee7d56c6ac7b283d9e8e2f')
        spec = study.plan()
        self.assertEqual(spec,read(p/'start.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        rows = read(p/'scores.json')
        s = study.summarize(rows,spec)
        self.assertEqual(dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')),read(p/'summary.json'))
        self.assertEqual((s['comparisons'],s['origins'],s['eligible']),(32,3,[]))
        self.assertFalse(s['authority'] or s['new_trials'] or s['qualification'])
        self.assertTrue(all(v['complete']==4 and not v['changed'] for v in s['profiles'].values()))
        self.assertEqual(s['profiles']['settle']['less_after_two'],1)
        self.assertEqual(s['profiles']['settle']['less_after_three'],3)
        self.assertEqual(s['profiles']['uniform']['retained'],2)
        first = next(iter(rows.values()))['profiles']
        first.pop('late')
        with self.assertRaisesRegex(ValueError,'omitted profile'):
            study.summarize(rows,spec)
        rows.popitem()
        with self.assertRaisesRegex(ValueError,'missing condition'):
            study.summarize(rows,spec)
