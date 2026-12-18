"""A hypothetical exposure cannot occur before both readbacks or use a failed transaction."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_support_opportunities as study
from phase4_support_opportunities import read,sha


class SupportOpportunities(unittest.TestCase):
    def test_interrupted_transaction(self):
        events = [dict(kind=a,start=353+2*i,step_m=-.00005,end=355+2*i,accepted=True,readback=i==0)
                  for i in range(2) for a in study.ARMS]
        rec = dict(checkpoint=dict(steps=353),observed=[],complete=False,events=events)
        self.assertEqual(study.schedule(rec)['ticks'],[355])
        rec['events'][1]['readback'] = False
        with self.assertRaisesRegex(ValueError,'command pair'):
            study.schedule(rec)

    def test_two_consecutive_observations(self):
        series = [0.,.10,0.,.09,.08,.11]
        row = dict(active=True,ticks=[355,357,359,361,363],end=364,
                   values=[{'psm3':dict(patch_mm=v)} for v in series])
        self.assertEqual(study.lead(row,'psm3','patch_mm',1),3)
        self.assertIsNone(study.lead(row,'psm3','patch_mm',3))

    def test_common_motion_and_unobserved_compression(self):
        xyz = np.zeros((14,24,3))
        tcp = np.tile(np.eye(3,4),(2,1,1))
        shift = np.array([.001,.002,.003])
        tcp[0,:,3] = shift
        np.testing.assert_allclose(study.relative(xyz+shift,tcp,0),0.)
        np.testing.assert_allclose(study.relative(xyz+[0.,.001,0.],tcp,1),0.)
        with self.assertRaisesRegex(ValueError,'incomplete rehearsal'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'b09f96048caf6347a392867add9f715ebe8fc3c8540069290ffd2684792916ec')
        self.assertEqual(sha(root/'lock.json'),'0ddab4f202d39059196c0389071ada85e502ef4f925a285effdbefb4b0392607')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual(list(report['opportunities'].values()),[0,0,16,11,24])
        self.assertEqual((report['active_images'],report['alarm_sides']),(0,7))
        self.assertFalse(report['visual_evidence'] or report['authority'] or report['qualification'])
        self.assertEqual(list(report['stats']['patch_mm']['1']['lead_ticks'].values()),[5])
        self.assertEqual(list(report['stats']['reserve_mm']['1']['lead_ticks'].values()),[5,1])
