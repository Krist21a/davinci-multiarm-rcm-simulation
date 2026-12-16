"""Trace an intact rejection through RGB-D acquisition, surface audit and integer sampling."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_resident_reference as diagnostic
import phase4_reference_edge as edge
import phase4_reference_rounding as study
from phase4_resident_reference import HOME,read,sha,STUDIES,SLOTS


class ReferenceDiagnosis(unittest.TestCase):
    def test_seals(self):
        for module,pin in ((diagnostic,'522600b571a724cd6403e017514658c3bbd0ec4719d75eabd9870eb0c1ca998b'),
                           (edge,'713276a8242c141571aed950172bfb9a1b27d8715267bdcf4a4052df8d3a0946'),
                           (study,'14969b6aad5f2f514852d7a482d0c67bb9022d6fe679712af603ab16e966c2ce')):
            folder = HOME/module.ID
            report = read(folder/'summary.json')
            self.assertEqual(sha(folder/'summary.json'),pin)
            self.assertEqual(sha(folder/'scores.json'),report['scores'])
            self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
            for key,value in read(folder/'start.json')['sources'].items():
                self.assertEqual(sha(ROOT/key),value,key)
            if module is edge:
                self.assertEqual(report['start'],sha(folder/'start.json'))
            else:
                self.assertEqual(report['lock'],sha(folder/'lock.json'))
                for key,value in read(folder/'lock.json').items():
                    self.assertEqual(sha(folder/(key+'.json')),value)

    def test_sensor_order_and_byte_equality(self):
        rgb = np.arange(12,dtype=np.uint8)
        z = np.array([.12,.13,.30,0.],dtype='<f4')
        images = diagnostic.replay(rgb,z.view('u1'),2,2,39,0)
        color,depth,valid = images
        np.testing.assert_array_equal(color,rgb.reshape(2,2,3)[::-1])
        np.testing.assert_array_equal(valid,[[False,False],[True,True]])
        seed = np.random.SeedSequence([39,1],spawn_key=(1,0))
        noise = np.random.default_rng(seed).standard_normal((2,2),dtype=np.float32)
        np.testing.assert_array_equal(depth[1],z[:2]+noise[1]*np.float32(.0005))
        np.testing.assert_array_equal(depth[0],[0.,0.])
        self.assertFalse(any(diagnostic.compare(images,images).values()))
        rival = deepcopy(images)
        rival[1].view('u1')[1,0] ^= 1
        self.assertEqual(diagnostic.compare(images,rival),dict(rgb=0,depth=1,valid=0))
        with self.assertRaises(ValueError):
            diagnostic.replay(rgb[:-1],z.view('u1'),2,2,39,0)

    def test_real_reference(self):
        folder = HOME/diagnostic.ID
        evidence = read(folder/'evidence.json')
        report = read(folder/'summary.json')
        self.assertEqual(report['matched'],8)
        self.assertEqual(report['exact'],dict(wide=0,narrow=0))
        self.assertEqual(report['isolated_wide'],[])
        failed = [(k,n) for k,group in evidence.items() for n,r in group.items() if not r['accepted']]
        self.assertEqual(failed,[(STUDIES[1].ID,SLOTS[-1])])
        row = evidence[STUDIES[1].ID][SLOTS[-1]]
        self.assertEqual(row['reason'],'no_aperture')
        bad, = row['witness']['bad']
        self.assertEqual([bad['x'],bad['y']],edge.SITE)
        self.assertGreater(bad['depth']-bad['expected'],.09)

    def test_surface(self):
        (i,j),ray = edge.narrow_location(253,249)
        self.assertEqual((i,j),(844,588))
        np.testing.assert_allclose(ray,[253.044745,249.015609],rtol=0,atol=1.e-6)
        folder = HOME/edge.ID
        rows,report = read(folder/'scores.json'),read(folder/'summary.json')
        for k,v in edge.summary(rows).items():
            self.assertEqual(report[k],v)
        self.assertEqual((report['count'],report['misses'],report['mixed'],report['narrow_misses']),(8,4,6,4))
        r = rows[STUDIES[1].ID][SLOTS[-1]]
        self.assertEqual(r['footprint']['miss'],5)
        self.assertEqual(r['wide']['kind'],r['narrow']['kind'])
        r['wide']['sheet_mm'] = 123.
        with self.assertRaises(ValueError):
            edge.summary(rows)

    def test_hybrid_is_diagnostic_only(self):
        folder = HOME/study.ID
        rows,scores = read(folder/'observations.json'),read(folder/'scores.json')
        self.assertEqual(list(rows),SLOTS)
        for n,group in rows.items():
            self.assertEqual(tuple(group),study.ORDER)
            for k,r in group.items():
                self.assertEqual(study.describe(r),scores[n][k])
                self.assertEqual(r['accepted'],(n,k)!=(SLOTS[-1],'new_new'))
        recent = rows[SLOTS[-1]]
        for k,r in recent.items():
            fail = k=='new_new'
            self.assertEqual(r['offset'],[183+fail,192])
            self.assertEqual(study.sites(r)[0]['sample'],[637,474-fail])
        for field,value in [('pixel',[69,58]),('allowed',True)]:
            r = deepcopy(recent['new_new'])
            r['path'][0][field] = value
            with self.assertRaises(ValueError):
                study.describe(r)


if __name__=='__main__':
    unittest.main()
