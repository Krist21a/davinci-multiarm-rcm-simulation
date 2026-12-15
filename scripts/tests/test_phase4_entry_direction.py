"""A separate sheet direction estimate cannot erase missing or inaccurate blade readings."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_entry_direction_replay as study
from phase4_entry_direction_replay import entry,fixture,read,sha


class DirectionEvidence(unittest.TestCase):
    def test_original_screen_includes_the_entire_interruption_and_all_angular_failures(self):
        home = fixture.HOME
        self.assertEqual(sha(study.PARENT),'269e242ac7c971ecc5923ee5b67ce318676437a3c4d0dbec7381fc95897e2172')
        prior = read(study.PARENT)
        self.assertFalse(prior['passed'] or prior['qualification'] or prior['online'] or prior['closure_authority'])
        self.assertEqual(sha(home/'finish.json'),prior['capture'])
        self.assertEqual(sha(home/'start.json'),read(home/'finish.json')['start'])
        self.assertEqual(sha(home/'optical/start.json'),read(entry.RECOVERY)['original_start'])
        for group,key in [('optical-recovery','optical'),('reach','lock')]:
            self.assertEqual(sha(home/group/'lock.json'),prior[key])
            self.assertEqual(sha(home/group/'start.json'),read(home/group/'lock.json')['start'])
        self.assertEqual(sha(home/'reach/scores.json'),prior['scores'])
        data = read(home/'reach/scores.json')
        self.assertTrue(all(prior[k]==v for k,v in entry.summarize(data['rows']).items()))
        self.assertEqual(sum(r['steps'] for r in data['support'].values()),1984)
        for record in data['support'].values():
            for arm in entry.ARMS:
                self.assertGreaterEqual(record[arm]['min_deep_nodes'],2)
                self.assertGreaterEqual(record[arm]['retained'],3)
                self.assertGreaterEqual(record[arm]['deepest_mm'],2.5)
        self.assertEqual(prior['all']['physical'],56)
        self.assertEqual(prior['all']['read'],41)
        self.assertEqual(prior['all']['optical'],35)
        for row in data['rows']:
            self.assertTrue(row['actual']['ok'])
            if row['slot']=='view_0':
                self.assertEqual(row['issue'],'interrupted_slot')
                self.assertIsNone(row['ms'])
            elif row['pose']=='yaw':
                self.assertEqual(row['issue'],'refused')
            elif row['pose']=='pitch':
                if row['issue'] is None:
                    self.assertGreater(row['measurement']['tip_mm'],.05)
                    self.assertLess(row['measurement']['target_mm'],.05)
                    self.assertGreater(row['optical']['error_mm'],.05)
                    self.assertLess(row['optical']['angle_deg'],.20)
                else:
                    self.assertEqual(row['issue'],'refused')
            else:
                self.assertTrue(row['ok'] and row['aligned']['ok'])
                self.assertLess(row['optical']['error_mm'],.05)

    def test_angular_diagnostic_preserves_every_prior_scored_slot(self):
        home = study.HOME
        folder = home/'orientation'
        self.assertEqual(sha(folder/'summary.json'),'da60251d6510affcd6d34480de52dc988abb49211901d4e5e7a918ef4c37d9ec')
        s = read(folder/'summary.json')
        self.assertEqual(s['prior'],sha(study.PARENT))
        self.assertFalse(s['qualification'] or s['online'] or s['closure_authority'] or s['new_families'])
        self.assertEqual(sha(home/'optical/lock.json'),s['optical'])
        self.assertEqual(sha(home/'optical/start.json'),read(home/'optical/lock.json')['start'])
        start = read(home/'optical/start.json')
        self.assertEqual(start['slots'],study.SLOTS)
        for path,digest in start['sources'].items():
            self.assertEqual(sha(ROOT/path),digest,path)
        self.assertEqual(sha(folder/'lock.json'),s['lock'])
        self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
        self.assertEqual(read(folder/'start.json'),dict(optical=s['optical']))
        self.assertEqual(sha(folder/'scores.json'),s['scores'])
        rows = read(folder/'scores.json')
        baseline = read(fixture.HOME/'reach/scores.json')['rows']
        self.assertEqual([r['sha256'] for r in rows],[r['sha256'] for r in baseline if r['slot']!='view_0'])
        self.assertTrue(all(s[k]==v for k,v in study.summarize(rows).items()))
        self.assertEqual(s['prior_failures'],14)
        self.assertEqual(s['detected'],14)
        for row,old in zip(rows,baseline[7:],strict=True):
            self.assertEqual(row['prior_ok'],old['ok'])
            self.assertEqual(row['state'],study.agreement(row['angle_deg']))
            self.assertEqual(row['state'],'compatible' if row['physical_deg']<=.20 else 'misaligned')
            self.assertTrue(row['ok'])
            self.assertLessEqual(row['ms'],200.)
            self.assertLessEqual(row['discrepancy_deg'],.10)
            self.assertLess(row['shift_mm'],.001)
            self.assertLessEqual(row['solved_deg'],.20)
        with self.assertRaises(ValueError):
            study.summarize(rows[1:])
        self.assertFalse(study.summarize([dict(rows[0],ok=False)]+rows[1:])['passed'])

    def test_uncertainty_band_and_bad_values(self):
        for degrees,expected in [(0.,'compatible'),(.1,'compatible'),(.10001,'unknown'),
                                 (.20,'unknown'),(.30,'unknown'),(.30001,'misaligned')]:
            self.assertEqual(study.agreement(degrees),expected)
        for degrees in [-.001,180.001,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                study.agreement(degrees)

    def test_inadequate_edge_support_prevents_orientation_solution(self):
        config = study.reach.constants()
        obs = dict(bound=True,digest='photo',axes=np.eye(3),depth_check_mm=.1,half_mm=.3)
        packet = dict(bound=True,late=False,ms=34.,reader_ms=33.,observation=obs)
        q = np.array([2.,-1.6,.012,-.12,-.25,.035])
        cases = [dict(packet,late=True),dict(packet,ms=200.01),dict(packet,bound=False)]
        for key,value in [('bound',False),('depth_check_mm',.251),('half_mm',.45),('axes',-np.eye(3))]:
            item = deepcopy(packet)
            item['observation'][key] = value
            cases.append(item)
        with patch.object(study.projection.tool_pose,'solve') as solve:
            for call in cases:
                with self.assertRaises(ValueError):
                    study.orient(config,q,call,np.eye(3))
            solve.assert_not_called()


if __name__=='__main__':
    unittest.main()
