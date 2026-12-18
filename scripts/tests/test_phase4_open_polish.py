"""Reject unresolved fits, ambiguous profiles, missing material and changed valid frames."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_open_polish_replay as study
from phase4_open_polish_replay import sensor,read,sha


class BladeFit(unittest.TestCase):
    def setUp(self):
        self.failed = dict(jaw='open',observed=False,failed_at='blade',profiles={
             'original':dict(valid=False),'station':dict(valid=False,updates_mm=[.1]*6,rms=[.3,.3,.1])})

    def test_only_clean_residual_after_last_iteration(self):
        self.assertTrue(sensor.eligible(self.failed))
        for change in [dict(observed=True),dict(jaw='closed'),dict(failed_at='wall'),dict(profiles={})]:
            self.assertFalse(sensor.eligible(dict(self.failed,**change)))
        for change in [dict(rms=[.6,.3,.1]),dict(rms=[.3,.3,.22]),dict(rms=[.3,np.nan,.1]),
                       dict(valid=True),dict(updates_mm=[.1]*5)]:
            item = deepcopy(self.failed)
            item['profiles']['station'].update(change)
            self.assertFalse(sensor.eligible(item))

    def test_no_new_evidence_from_failed_views(self):
        old = dict(self.failed,failed_at='wall',observed=True)
        with patch.object(sensor.base,'measure',return_value=old) as camera:
            self.assertIs(sensor.measure(None,None,None,None,None),old)
            camera.assert_called_once()
        with patch.object(sensor.base,'measure',side_effect=[self.failed,dict(old,arrival=True)]):
            self.assertIs(sensor.measure(None,None,None,None,None),self.failed)

    def test_rank_and_reproduction_required(self):
        rows = np.ones((119,5))
        report = self.failed['profiles']['station']
        for project in (lambda p,t,y:np.ones((len(y),3)),
                        lambda p,t,y:np.tile(t,(len(y),1))):
            with self.assertRaises(ValueError):
                sensor.refine(None,rows,[0.,0.,0.],dict(updates_mm=[]),project,report)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'1f7622c724cdddc3573df7d164d24f8a439f35873e28df857932a06b4c780acb')
        self.assertEqual(sha(root/'lock.json'),'ea12a6c3b1ab94c276171f20ef05e974c2d3dbb53958c390e307f24fc8c0fc0e')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['unchanged'],report['extended'],report['recovered']),(67,1,1))
        self.assertEqual(report['test']['continued']['n'],0)
        self.assertTrue(report['passed'])
        self.assertFalse(report['authority'] or report['qualification'])
