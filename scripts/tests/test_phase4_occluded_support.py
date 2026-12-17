"""Independent support measurements can only complete a truly missing comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_occluded_support_replay as study
from phase4_occluded_support_replay import fallback,HOME,read,sha,ROOT,SLOTS


def fixture():
    points = [[40.,20.+i] for i in range(4)]
    xyz = np.zeros((4,4,3))
    xyz[:,0,2] = xyz[:,2,2] = .15
    xyz[:,2,0] = .012
    facts = dict(xyz=xyz.tolist(),sheet_pixels=1000,surface_pixels=1200)
    current = dict(points=points,facts=facts,measurement=dict(action='missing'))
    first = dict(current,current=deepcopy(current))
    previous = deepcopy(first)
    event = dict(timing=dict(functional=False),initial_reply=first,
                 adjacent=dict(reply=previous,anchored=deepcopy(current)))
    return event,dict(deepcopy(current),alignment=fallback.CHOICE,current=None)


class Supplement(unittest.TestCase):
    def test_anchored_and_current_spans(self):
        event,shot = fixture()
        self.assertTrue(fallback.verify(event,shot)['accepted'])
        self.assertEqual(study.negatives(event,shot),4)
        for i in range(2):
            shot['facts']['xyz'][i][2] = [0.,0.,0.]
        self.assertFalse(fallback.verify(event,shot)['accepted'])

    def test_measured_veto_cannot_be_superseded(self):
        for action in ('dispersion','overstretch_veto','would_pull','in_band'):
            event,shot = fixture()
            event['adjacent']['anchored']['measurement']['action'] = action
            self.assertFalse(fallback.missing(event))
            with self.assertRaises(ValueError):
                fallback.verify(event,shot)
        event,shot = fixture()
        event['initial_reply']['points'][0][0] += 3.
        self.assertFalse(fallback.verify(event,shot)['accepted'])
        event,shot = fixture()
        event['adjacent']['reply']['facts']['xyz'][0][2][0] += .001
        event['adjacent']['reply']['facts']['xyz'][1][2][0] += .001
        self.assertFalse(fallback.verify(event,shot)['accepted'])

    def test_pinned_history(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'61fcbb69a1689207f7074affb0ef968b47c5305789fea62589ff8eb7a552a6c7')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'48d6e033ecc5cb6f1775658e8172ddecbae756d3a44a928bc255feb5418e509d')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertTrue(summary['passed'])
        self.assertEqual([summary[k] for k in ('images','unchanged','attempts','recovered','negatives',
                                               'eligible','new_cuts')],[68,66,2,2,8,2,0])
        for name in (SLOTS[0],SLOTS[3]):
            row = rows[name]['third_near']
            self.assertTrue(row['verified'] and row['chart_ready'])
            self.assertTrue(all(v['agrees'] for v in row['grades'].values()))
            self.assertTrue(all(v['action']=='in_band' and len(v['rows'])>=3 for v in row['metrics'].values()))


if __name__=='__main__':
    unittest.main()
