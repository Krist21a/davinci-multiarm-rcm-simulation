"""No inference from a veto alone. Keep partial, complete and earlier exposures in the audit."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_return_foreground as foreground
import phase4_seam_visibility as contrast
from phase4_return_foreground import ROOT,HOME,read,sha


class TerminalApertureTests(unittest.TestCase):
    def archive(self,module,pin):
        p = HOME/module.ID
        self.assertEqual(sha(p/'summary.json'),pin)
        cfg,summary,rows = [read(p/(k+'.json')) for k in ('start','summary','scores')]
        for k,digest in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),digest)
        self.assertEqual(summary['lock'],sha(p/'lock.json'))
        self.assertEqual(summary['scores'],sha(p/'scores.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        s = module.summarize(rows,cfg)
        self.assertEqual(s,{k:summary[k] for k in s})
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        return cfg,rows,s

    def test_real_wall_in_complete_and_incomplete_trials(self):
        cfg,rows,s = self.archive(foreground,'1a23ad1135614b6be653b607134a10b226584f3ae2266ce9eadff7d6335dd287')
        self.assertEqual(s['shots'],24)
        self.assertEqual(s['primary'],dict(full=9,earlier=0,partial=0))
        self.assertFalse(s['universal'])
        self.assertEqual(max(s['counts']['full']),9)
        self.assertFalse(any(s['counts']['earlier']+s['counts']['partial']))
        hits = [k for k,v in s['live'].items() if v['blocked']]
        self.assertEqual([s['live'][k]['lost'] for k in hits],[18,18,17])
        for key in hits:
            row = rows[key]
            ray, = row['mesh']['rays']
            self.assertEqual(ray['xy'],[250,265])
            self.assertEqual(ray['kind'],'wall')
            self.assertLess(abs(ray['error_mm']),.25)
            self.assertFalse(any(ray['sensitive']))
            self.assertEqual(s['live'][key]['accepted'],0)
        for name in ('unregistered','changed','approval','depth','mesh'):
            copy = deepcopy(rows)
            item = copy[hits[0]]
            if name=='unregistered':
                del copy[hits[-1]]
            elif name=='changed':
                item['aperture']['blocked'] = []
            elif name=='approval':
                item['fields'][foreground.INDEX]['accepted'] = True
            elif name=='depth':
                item['mesh']['rays'][0]['depth_mm'] = 0.
            else:
                item['mesh']['lost'] = 17
            with self.assertRaises(Exception):
                foreground.summarize(copy,cfg)

    def test_orphaned_transverse_link_is_not_a_separate_visible_face(self):
        for n in range(2,19,2):
            edges = foreground.SEAM[:n]
            mesh = foreground.sheet.topology(edges)[0]
            self.assertTrue(np.array_equal(mesh,foreground.sheet.topology(edges[:-2]+edges[-1:])[0]))
            self.assertFalse(np.array_equal(mesh,foreground.sheet.topology(edges[:-1])[0]))

    def test_valid_far_return_is_distinct_from_missing_depth(self):
        z = np.array([0.,223.,129.,80.,130.,129.,129.])
        a = np.array([128.,128.,128.,128.,128.,127.,128.])
        b = np.array([0.,0.,0.,0.,132.,131.,130.])
        selected,label,visible = contrast.evidence(z,a,b)
        self.assertEqual(visible.tolist(),[True]*4+[False]*3)
        self.assertEqual(selected.tolist(),[True]*6+[False])
        self.assertEqual(label.tolist(),['missing','severed','remaining','neither','neither','neither','both'])
        with self.assertRaises(Exception):
            contrast.evidence(z*np.nan,a,b)

    def test_depth_evidence_bound_to_the_same_frames(self):
        cfg,rows,s = self.archive(contrast,'103ea0eb20eefc725c30318082fa3a4afafda220e80b09eb817ad8bc35c2640e')
        self.assertEqual(s['shutters'],16)
        for tag,n,basis in [('wide18',51,'severed'),('wide17',7,'remaining'),
                            ('narrow18',3196,'severed'),('narrow17',479,'remaining')]:
            v = s['totals'][tag]
            self.assertEqual((v['total'],v['visible'],v[basis]),(n,n,n))
        for k in ('remaining','duplicate','absent','depth'):
            bad = deepcopy(rows)
            v = next(iter(bad.values()))['views']['narrow']
            ray = v['rays'][0]
            if k=='remaining':
                ray[5] = k
            elif k=='duplicate':
                v['rays'].append(ray)
            elif k=='absent':
                ray[4] = 0.
            else:
                ray[2] = ray[3]
            with self.assertRaises(Exception):
                contrast.summarize(bad,cfg)


if __name__=='__main__':
    unittest.main()
