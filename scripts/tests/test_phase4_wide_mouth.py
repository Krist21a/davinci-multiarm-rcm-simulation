"""Visible bilateral mouth bounds, unmodified sensor controls and paired regressions."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_wide_mouth_replay as study
from phase4_wide_mouth_replay import read,sha,sensor


class VisibleMouth(unittest.TestCase):
    def setUp(self):
        u,d = np.meshgrid(np.arange(-18,19)+sensor.CENTRE,np.arange(43.))
        self.u,self.d = u,d
        self.flat = d<=30.

    def observe(self,lo,hi):
        pixels = self.flat&((self.d<=19.)|(self.u<=lo)|(self.u>=hi))
        return sensor.mouth(self.u,self.d,pixels)

    def test_two_visible_walls_required(self):
        self.assertEqual(sensor.mouth(self.u,self.d,self.flat),(sensor.CENTRE,False))
        self.assertEqual(self.observe(-5.5,.5),(-2.5,True))
        for lo,hi in ((-30.,2.5),(-3.5,30.),(-2.5,.5),(-4.5,7.5),(-15.5,13.5)):
            with self.assertRaises(sensor.Unreadable):
                self.observe(lo,hi)

    def test_original_pairs_and_controls(self):
        folder = ROOT/'validation/task'/study.ID
        plan,lock,report,stats = (read(folder/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),stats['lock'])
        self.assertEqual(sha(folder/'scores.json'),stats['scores'])
        self.assertEqual(sha(folder/'summary.json'),'52cd1fa6bb872095d163c86e586327d33a94be0ba4661264ed67ee362e51b8af')
        self.assertEqual(plan['previous'],study.PIN)
        for k,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),digest,k)
        self.assertEqual(len(lock['files']),12)
        earlier = read(study.HOME/'scores.json')
        stopped = read(study.CURVED/'scores.json')
        expected = [r for name in study.rig.NAMES for r in stopped[name]]
        for old,new in zip(earlier+expected,report['poses']+report['triplets'],strict=True):
            self.assertEqual(new['previous'],old['surface'])
            self.assertEqual(new['digest'],old['digest'])
            self.assertEqual(new['stamp'],old['stamp'])
            self.assertEqual(new['correct'],new['surface']==new['expected'] and new['timely'])
            self.assertEqual(new['lost'],not new['correct'] and new['previous']==new['expected'])
            self.assertEqual(new['gained'],new['correct'] and new['previous']!=new['expected'])
            self.assertNotEqual(new['digest'],new['adverse']['digest'])
        for k,v in study.summarize(report).items():
            self.assertEqual(stats[k],v,k)
        self.assertFalse(stats['authority'] or stats['qualification'] or stats['new_families'])
        self.assertFalse(stats['passed'])
        self.assertEqual([stats['stations'][k] for k in ('correct','gained','lost','unknown','errors','adverse')],
                         [171,26,1,9,0,180])
        self.assertEqual([stats['triplets'][k] for k in ('correct','gained','lost','unknown','errors','adverse')],
                         [39,0,1,1,0,40])
        self.assertEqual([i for i,r in enumerate(stats['by_position']) if r['passed']],[0,3,4,5,6])
        self.assertEqual([r['broken'] for r in report['poses'] if r['lost']],[10])
        self.assertEqual([r['state'] for r in report['triplets'] if r['lost']],[[5,5,5]])
        report['poses'][0]['digest'] = report['triplets'][0]['digest']
        with self.assertRaises(ValueError):
            study.summarize(report)


if __name__=='__main__':
    unittest.main()
