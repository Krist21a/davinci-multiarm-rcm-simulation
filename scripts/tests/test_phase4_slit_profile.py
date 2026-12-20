"""Regression checks for the unmarked depth-transition profile, with no action permission."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_slit_profile_archive as archive
from phase4_slit_profile_archive import study,ROOT,HOME,read,sha,optics


class SlitProfileTests(unittest.TestCase):
    def test_depth_step_requires_real_distant_returns(self):
        z = np.full((101,101),.13,np.float32)
        z[:50,:50] = .22
        z[:47,50:] = .22
        rgb = np.full((101,101,3),[157,62,75],np.uint8)
        def measure():
            return optics.profile(rgb,z,np.array([50.,50.]),0.)['summary']
        data = measure()
        self.assertEqual(data,dict(tilt_px=3.,spread_px=1.5,offset_px=2.,valid=32))
        z[z>.17] = 0.
        self.assertIsNone(measure())
        z[:40] = .22
        self.assertIsNone(measure())
        with self.assertRaises(optics.Unreadable):
            optics.profile(rgb,z,np.array([1.,1.]),0.)

    def test_both_sides_and_unique_transition(self):
        self.assertIsNone(optics.summarize([None]*5+[1.]*27))
        self.assertEqual(optics.summarize([0.]*12+[None]*8+[1.]*12)['tilt_px'],1.)
        z = np.full((101,101),.13,np.float32)
        z[:42] = .22
        z[50:57] = .22
        rgb = np.full((101,101,3),[157,62,75],np.uint8)
        profile = optics.profile(rgb,z,np.array([50.,50.]),0.)
        self.assertIsNone(profile['summary'])
        self.assertEqual(profile['columns'],[None]*32)

    def archive(self,module,pin):
        p = HOME/module.ID
        cfg,summary,rows = [read(p/(k+'.json')) for k in ('start','summary','scores')]
        self.assertEqual(sha(p/'summary.json'),pin)
        self.assertEqual(summary['scores'],sha(p/'scores.json'))
        self.assertEqual(summary['lock'],sha(p/'lock.json'))
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        for key,digest in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/key),digest)
        self.assertFalse(summary['authority'] or summary['new_trials'] or summary['qualification'])
        return cfg,summary,rows

    def test_development_and_missing_evidence(self):
        cfg,s,rows = self.archive(study,'961e81ea1d700d5af513f909518dc013c04793f02530981dcdaa6fa96f4f44ab')
        report = study.assess(rows,cfg)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual(s['shots'],24)
        for result in s['results'].values():
            self.assertEqual(result['ordered'],dict(tilt=True,spread=True,offset=False))
            g = result['groups']
            self.assertEqual([g[k]['measured'] for k in ('full','partial','earlier')],[11,5,8])
            self.assertLess(g['earlier']['tilt'][0],g['full']['tilt'][1])
            self.assertGreater(g['earlier']['tilt'][1],g['full']['tilt'][0])
        for item in ('missing','depth','profile','coverage','group'):
            bad = deepcopy(rows)
            k = cfg['keys'][1]
            row = bad[k]
            centre = optics.ORIGINS[0]
            if item=='missing':
                del bad[k]
            elif item=='depth':
                row['blank'] = row['profiles']
            elif item=='profile':
                row['profiles'][centre]['columns'] = [None]*32
            elif item=='coverage':
                row['coverage'][centre][0] += 1
            else:
                row['group'] = 'partial'
            with self.assertRaises(Exception):
                study.assess(bad,cfg)

    def test_distinct_frames_do_not_imply_new_material_states(self):
        cfg,s,rows = self.archive(archive,'1756681735a10ecd842c087b798105e8ae926a3f88be7752d8706793d9476d1c')
        cfg.update(known_states=s['known_states'])
        result = archive.summarize(rows,cfg)
        self.assertEqual(result,{k:s[k] for k in result})
        self.assertEqual([s[k] for k in ('shots','unique_pairs','overlap_pairs','material',
                         'overlap_material','partial','prior_candidates')],[36,36,0,6,4,0,36])
        for v in s['results'].values():
            self.assertEqual(v['measured'],36)
            self.assertTrue(all(v['ordered'].values()))
        self.assertEqual(sum(r['mapped'] for r in rows.values()),2)
        next(iter(rows.values()))['mapped'] = False
        with self.assertRaises(Exception):
            archive.summarize(rows,cfg)


if __name__=='__main__':
    unittest.main()
