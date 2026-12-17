"""Reproduce all 52 path preflights and reject stale or inconsistent image pairs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_path as study
from phase4_second_path import read,sha,HOME,ID,control


class PathTest(unittest.TestCase):
    def test_roster(self):
        root = HOME/ID
        plan,rows,report = [read(root/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(root/'summary.json'),'a444e4aa728a5f2cd150df0d8ff2e876374f6d4523675eb615decd3d868272d5')
        self.assertEqual(report,dict(study.summarize(rows),start=sha(root/'start.json'),
                                     scores=sha(root/'scores.json')))
        for path,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual([report[k] for k in ('histories','interrupted','pairs','paths','corroborated')],
                         [52,6,46,39,22])
        self.assertGreater(report['minimum_mm'],1.)
        self.assertEqual(report['stops'],{'inconsistent second target':7})
        self.assertFalse(report['authority'] or report['qualification'])
        next(v['plan'] for v in rows.values() if v and v['plan'])['min_clearance_mm'] = .399
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_refuse_stale_or_discrepant_pair(self):
        rows = [dict(stamp=1.+.05*i,steps=248+i,shutter=dict(sensor=8,serial=11+i)) for i in range(2)]
        station = dict(cam_R=np.eye(3),cam_t=np.zeros(3))
        def read_frame(item,*unused):
            return item
        first = dict(target=np.zeros(3),q=np.zeros(6),u=np.array([1.,0.,0.]),
                     v=np.array([0.,1.,0.]),digest='a'*64)
        second = dict(first,digest='b'*64)
        with patch.object(control,'reading',read_frame):
            self.assertEqual(control.pair([first,second],rows,station,None)[1],0.)
            for changed in (first,dict(second,target=np.array([0.,.000051,0.])),dict(second,q=np.ones(6))):
                with self.assertRaises(ValueError):
                    control.pair([first,changed],rows,station,None)
            rows[1]['stamp'] = rows[0]['stamp']
            with self.assertRaises(ValueError):
                control.pair([first,second],rows,station,None)


if __name__=='__main__':
    unittest.main()
