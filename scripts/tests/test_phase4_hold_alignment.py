"""Every fixed alignment must retain all real pixels, false controls and original decisions."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_alignment as study
import phase4_hold_alignment_v2 as fixed
from phase4_hold_alignment_v2 import read,sha,HOME,ID,worker


class AlignmentTest(unittest.TestCase):
    def test_principal_points(self):
        offsets = worker.OFFSETS
        self.assertEqual(len(set((x%4,y%4) for x,y in offsets)),16)
        for k,(dx,dy) in enumerate(offsets):
            grid = study.axes(k)
            fx,fy,cx,cy = worker.intrinsics(k)
            self.assertEqual((fx,fy,cx,cy),(study.FOCUS,study.FOCUS,175.5-dx,159.5-dy))
            for values,n,count,c in zip(grid,study.work.SHAPE,study.SHAPE,(cy,cx),strict=True):
                pixels = values.ravel()
                self.assertTrue(np.all((pixels>=0)&(pixels<n)))
                rays = (np.arange(count)-c)/study.FOCUS
                self.assertLessEqual(np.max(np.abs((pixels-(n-1)/2)-rays*study.work.FOCAL)),.5)
        for k in (-1,16,True):
            with self.assertRaises(ValueError):
                worker.intrinsics(k)

    def test_frame_protocol(self):
        z = np.full(study.SHAPE,.2,np.float32)
        rgb = np.zeros((*study.SHAPE,3),np.uint8)
        stream = BytesIO()
        with patch.multiple(study.io,RGB=rgb.shape,DEPTH=z.shape):
            study.transmit(stream,13,[(rgb,z),(rgb,z)])
        stream.seek(0)
        self.assertEqual(stream.read(1),bytes([13]))
        for a,b in worker.native.receive(stream):
            self.assertTrue(np.array_equal(a,rgb) and np.array_equal(b,z))
        self.assertFalse(stream.read(1))

    def test_archive(self):
        folder = HOME/ID
        plan,lock,rows,r = [read(folder/(name+'.json')) for name in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'1d46c24924afbec0642cb2f60180ec956376e2b2e80528684be03b7041f10d39')
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(HOME/fixed.FIRST.name/'start.json'),fixed.PROOF)
        self.assertEqual(plan['interrupted'],fixed.PROOF)
        interrupted = read(HOME/fixed.FIRST.name/'start.json')
        self.assertTrue(all(plan[k]==v for k,v in interrupted.items() if k not in ('id','sources')))
        self.assertEqual(plan['offsets'],list(map(list,worker.OFFSETS)))
        for path,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),digest,path)
        self.assertEqual(r,dict(study.summarize(rows),lock=sha(folder/'lock.json'),scores=sha(folder/'scores.json')))
        self.assertEqual(r['calls'],16*72)
        self.assertFalse(r['authority'] or r['qualification'] or r['new_families'])
        for phase in r['phases'].values():
            self.assertEqual(phase['missing_post'],4)
            for role,n in [('reference',16),('uncut',16),('post',12),('absent',16),('lost',12)]:
                self.assertEqual(phase[role]['n'],n)
                if role in ('absent','lost'):
                    self.assertEqual(phase[role]['actions'],{'missing':n})
                elif phase['passed']:
                    self.assertEqual(phase[role]['actions'],{'in_band':n})
                    self.assertEqual(phase[role]['same_action'],n)
        bad = deepcopy(rows)
        del bad['1'][study.NAMES[0]]['post']
        with self.assertRaises(ValueError):
            study.summarize(bad)
        bad = deepcopy(rows)
        bad['0'][study.NAMES[0]]['post']['good'] = False
        with self.assertRaises(ValueError):
            study.summarize(bad)
        self.assertEqual((r['eligible'],r['choice']),([10],10))
        self.assertEqual(worker.OFFSETS[10],(-1,-1))
        selected = r['phases']['10']
        self.assertEqual(selected['used']['post']['[1, 14]'],12)
        self.assertLess(selected['post']['max_error_mm'],.032)
        self.assertFalse(r['phases']['0']['passed'])


if __name__=='__main__':
    unittest.main()
