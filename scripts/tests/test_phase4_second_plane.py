"""An uncut reference may veto a new image but cannot identify a new local landmark."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_plane as study
from phase4_second_plane import HOME,ID,read,sha,surface


class PlaneTest(unittest.TestCase):
    def test_stale_or_open_reference(self):
        u,v = np.eye(3)[:2]
        mark = dict(prefix=0,point_m=[0.,.002,.13],displacement_m=[0.,.002,0.],cross_checked=False)
        cam = dict(cam_R=np.eye(3),cam_t=np.zeros(3))
        image = dict(digest='a'*64,observed=True,bound=True,state='near',jaw='closed',u=u,v=v,
                     tip_m=[0.,0.,.13],depth_check_mm=.1,detail=dict(mode='measured',landmark=mark))
        row = dict(consumed=True,digest=image['digest'],steps=177,call=dict(result=image),stamp=13.,
                   shutter=dict(serial=8,stamp=13.,sensor=2),jaws=[0.,0.])
        result = surface.reference(row,cam)
        np.testing.assert_allclose(result['centre'],[0.,.0021,.13])
        for key,value in (('steps',176),('stamp',12.),('consumed',False),('digest','c'*64),('jaws',[.5,.5])):
            with self.assertRaises(ValueError):
                surface.reference(dict(row,**{key:value}),cam)
        mark['prefix'] = 3
        with self.assertRaises(ValueError):
            surface.reference(row,cam)

    def test_fixed_comparison(self):
        folder = HOME/ID
        plan,lock,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'cfdb94fb6da42ca175e1b6215186769f1999f930514c8ea74f64c7ad2eeb691e')
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        self.assertEqual(report,dict(study.summarize(rows),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
        for file,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual(report['frames'],104)
        self.assertEqual([report['plane'][g]['precise'] for g in ('history','new','near')],[1,0,0])
        self.assertEqual(report['sweep_original_precision']['joint'],0)
        self.assertFalse(report['authority'] or report['qualification'])
        self.assertEqual(rows[study.RECENT[0]]['reason'],'current or reference angle refused')
        rows[study.RECENT[0]]['near']['changes_mm'][0] = .151
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
