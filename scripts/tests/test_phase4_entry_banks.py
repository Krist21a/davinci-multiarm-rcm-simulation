"""The real reference failure and stereo support must remain distinct."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis','task','learn','vision')]
import phase4_entry_banks_audit as audit


class EntryBanks(unittest.TestCase):
    def test_earliest_failed_test_not_missing_lifts(self):
        clean = dict(visible=True,cycle=1.5,mask=True,lifted=True)
        for patch,expected in [({},'ok'),(dict(visible=False,cycle=None),'visibility'),
                               (dict(cycle=1.500001,mask=False),'cycle'),(dict(cycle=None),'cycle'),
                               (dict(mask=False),'mask'),(dict(lifted=False),'plane')]:
            with self.subTest(expected=expected):
                item = dict(valid=expected=='ok',sides=[dict(clean,lifted=expected=='ok'),dict(clean,**patch)])
                self.assertEqual(audit.station(item),expected)
                item['valid'] = not item['valid']
                with self.assertRaises(ValueError):
                    audit.station(item)

    def test_same_ray_and_support_do_not_fill_foreground(self):
        for scale in (1.,8.):
            n = int(20*scale)
            mask = np.zeros((2*n+1,2*n+1),dtype=np.uint8)
            depth = np.full_like(mask,.213,dtype=float)
            mask[n,n+int(2*scale)] = 2
            point = audit.support((mask,depth),audit.bias.CENTER,scale)
            self.assertEqual(point,dict(center='other',depth_mm=213.,nearest=2.))
            depth[n,n+int(2*scale)] = 0
            self.assertIsNone(audit.support((mask,depth),audit.bias.CENTER,scale)['nearest'])
            mask[n,n] = 1
            with self.assertRaises(ValueError):
                audit.support((mask,depth),[0.,0.],scale)
            self.assertEqual(audit.support((mask,depth),audit.bias.CENTER,scale)['center'],'face')

    def test_real_refusals_and_material_rays(self):
        folder = ROOT/'validation/task'/audit.ID
        report = audit.read(folder/'summary.json')
        self.assertEqual(report['lock'],audit.sha(folder/'lock.json'))
        self.assertEqual(report['scores'],audit.sha(folder/'scores.json'))
        self.assertEqual(audit.sha(folder/'start.json'),audit.read(folder/'lock.json')['start'])
        grades = audit.read(folder/'scores.json')
        summary = audit.summarize(grades)
        self.assertEqual(summary,{k:report[k] for k in summary})
        self.assertEqual(summary['entry'],{'missing_entry_stations':7,'centerline':1})
        self.assertEqual(summary['losses'],[{'cycle':7,'ok':1},{'ok':8},{'ok':8}])
        for lens in ('wide','narrow'):
            self.assertEqual(summary['points']['anchor_'+lens]['material'],{'rim':16})
        for side in summary['sides'].values():
            self.assertEqual(side['visible'],8)
            self.assertEqual(side['masks'],8)
        self.assertFalse(summary['authority'])
