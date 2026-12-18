"""Second placement is bounded, optical, and tested against the full retired series."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_second_registration_replay as study
from phase4_second_registration_replay import local,read,sha


class SecondRegistration(unittest.TestCase):
    def test_components_in_camera_frame(self):
        u,v,n = np.eye(3)[[1,2,0]]
        residual = .00002*u-.00012*v+.00015*n
        for mode,delta in [('width',.00002*u),('length',-.00012*v),('plane',.00002*u-.00012*v)]:
            np.testing.assert_allclose(local.displacement(mode,residual,u,v),delta,atol=1.e-12)
        for mode,vec,axis in [('other',residual,u),('plane',np.nan*u,u),
                              ('length',.00041*v,u),('width',residual,v)]:
            with self.assertRaises(ValueError):
                local.displacement(mode,vec,axis,v)

    def test_wrong_exposure_window(self):
        rows = [dict(steps=s,shutter=dict(serial=i)) for i,s in enumerate((264,265),13)]
        for key in ('steps','serial'):
            altered = deepcopy(rows)
            if key=='serial':
                altered[1]['shutter'][key] += 1
            else:
                altered[1][key] += 1
            with self.assertRaisesRegex(ValueError,'unbound second'):
                local.propose(None,None,altered,None,None,None,None,None,'plane')

    def test_archived_scores(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'a4a9263beb3c08c2ea8c4d8fff326b0955882a7aef2d8d6712554b7898b435c9')
        self.assertEqual(sha(root/'lock.json'),'e8fc341c2b8a7331d726dadc1b68a210e338dbe9c05093bf37c909fc19823abe')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(study.registration(),read(root/'start.json'))
        rows = read(root/'scores.json')
        stats = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(stats,lock=sha(root/'lock.json'),
                                                      scores=sha(root/'scores.json')))
        self.assertFalse(stats['authority'] or stats['qualification'] or stats['new_cuts'])
        self.assertEqual(stats['chosen'],'length')
        for attack in ('missing','baseline','travel','digest','exact','offset'):
            bad = deepcopy(rows)
            case = next(x for x in bad.values() if x)
            record = case['results']['length']
            if attack=='missing':
                bad.popitem()
            elif attack=='baseline':
                case['actual']['newly_dead_edges'] -= 1
            elif attack=='travel':
                record['travel_mm'] = 2.01
            elif attack=='digest':
                record['registration']['sources'][1] = record['registration']['sources'][0]
            elif attack=='offset':
                record['tests'][-1]['offset'] = [0.,0.]
            else:
                record['tests'][0]['lost'] = 9
            with self.assertRaises(ValueError):
                study.summarize(bad)
