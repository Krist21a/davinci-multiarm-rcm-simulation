"""Post-cut observability and isolated geometry must not become a motion permission."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','tests','learn','build')]
import phase4_post_support as post
import phase4_post_partition as parts
import phase4_post_relief as relief
import phase4_return_aperture as aperture
from phase4_post_support import HOME,ROOT,read,sha,run


class ReturnEvidence(unittest.TestCase):
    def test_post_cut_rank_is_not_independent_replication(self):
        p = HOME/aperture.ID
        self.assertEqual(sha(p/'summary.json'),'3800f215ad701ad65a1815aa459bc34620211339df56774ddbd19d390be5621f')
        cfg = read(p/'start.json')
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        for key,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/key),h,key)
        rows = read(p/'scores.json')
        report = aperture.summarize(rows,cfg)
        self.assertEqual(read(p/'summary.json'),dict(report,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertEqual((report['n'],report['histories'],report['alarms'],report['alarm_histories']),(27,4,2,1))
        self.assertTrue(report['tests']['proximal']['separated'] and report['tests']['change']['separated'])
        self.assertFalse(report['tests']['distal']['separated'] or report['authority'] or report['qualification'])
        self.assertEqual((report['blank_depth'],report['uncut']),(162,0))
        rows[run.ID][post.SLOTS[0]]['values']['change'] = None
        self.assertFalse(aperture.summarize(rows,cfg)['tests']['change']['separated'])
        rows[run.ID][post.SLOTS[0]]['values']['proximal'] = 0.
        self.assertFalse(aperture.summarize(rows,cfg)['tests']['proximal']['separated'])
        self.assertIsNone(aperture.width(dict(sections=[None]*4)))
        item = dict(banks=[[0,1],[0,4]],width=1.)
        self.assertIsNone(aperture.width(dict(sections=[item]*4)))

    def test_chord_exact_even_after_rotation(self):
        before = np.zeros((4,24,3))
        before[:,:,0] = np.arange(24)*.001
        xyz = before.copy()
        xyz[:,12:,0] += .0003
        v = parts.partition(before,xyz,9,22)
        self.assertAlmostEqual(v['total_mm'],-.3)
        self.assertAlmostEqual(v['terms_mm']['centre'],-.3)
        for side in ('left_side','right_side'):
            self.assertAlmostEqual(v['terms_mm'][side],0.)
            self.assertAlmostEqual(v['direct_mm'][side],0.)
        xyz[:,12:,2] += np.array([2.,4.,1.,3.])[:,None]*.001
        v = parts.partition(before,xyz,1,22)
        self.assertAlmostEqual(sum(v['terms_mm'].values()),v['total_mm'])
        self.assertEqual(set(v['middle']),{4,7})
        rigid = parts.partition(before,.02+before[:,:,[1,0,2]],1,22)
        self.assertAlmostEqual(rigid['total_mm'],0.)
        with self.assertRaises(ValueError):
            parts.partition(before,xyz,12,22)

    def test_replay_preserves_rotation_and_has_a_fixed_prefix(self):
        start = np.broadcast_to(np.eye(3,4),(2,3,4)).copy()
        u = np.array([.6,.8,0.])
        for mm in relief.PROFILE.values():
            poses = relief.poses(start,u,mm)
            self.assertEqual(poses.shape,(57,2,3,4))
            self.assertTrue((poses[:45]==start).all())
            self.assertTrue((poses[:,:,:,:3]==start[:,:,:3]).all())
            self.assertTrue((poses[50:]==poses[50]).all())
            np.testing.assert_allclose(poses[-1,:,:,3]@u*1000.,[mm[0],-mm[1]],atol=1.e-12)
        with self.assertRaises(ValueError):
            relief.poses(start,u,[.05,-.05])

    def test_unobserved_span_stays_missing(self):
        rows = read(HOME/post.ID/'scores.json')
        for r in rows.values():
            self.assertTrue(all(q['span']['action']=='missing' for q in r['readings'].values()))
            self.assertEqual(sum(q[0]['depth'] for q in r['coverage'][post.POST]),2)
            self.assertTrue(r['joint'] and r['stationary'] and r['fixed'])
            self.assertFalse(r['blade']['valid'])
            self.assertEqual(r['actual']['right']['action'],'overstretch_veto')
            self.assertEqual(r['actual']['full']['action'],'in_band')
        rows[post.SLOTS[0]]['stationary'] = False
        with self.assertRaises(ValueError):
            post.summarize(rows)

    def test_independent_image_read_cannot_spend_a_ticket(self):
        rows = read(HOME/parts.ID/'scores.json')
        for g,group in rows.items():
            for x in group.values():
                self.assertEqual(x['optical']['used'],g==parts.CONTROL)
                self.assertTrue(x['optical']['valid'])
                self.assertEqual(x['optical']['prefix'],7)
                self.assertLessEqual(x['optical']['tip_mm'],.40)
        rows[run.ID][post.SLOTS[0]]['loaded']['left']['terms_mm']['centre'] += .01
        with self.assertRaises(ValueError):
            parts.summarize(rows)

    def test_seals_and_comparisons(self):
        for module,h in ((post,parts.PIN),(parts,relief.PIN),(relief,'7d763dbb6530c6a9e1455775ca801aa095313b6abf7ca2f8cff3d4a25c430a69')):
            p = HOME/module.ID
            self.assertEqual(sha(p/'summary.json'),h)
            self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
            for key,digest in read(p/'start.json')['inputs'].items():
                self.assertEqual(sha(ROOT/key),digest,key)
            rows = read(p/'scores.json')
            summary = module.summarize(rows)
            self.assertEqual(read(p/'summary.json'),dict(summary,lock=sha(p/'lock.json'),
                             scores=sha(p/'scores.json')))
            self.assertFalse(summary['authority'] or summary['qualification'] or summary['independent_trials'])
        self.assertEqual(summary['profiles'],42)
        for g,section in summary['groups'].items():
            self.assertTrue(all(x['contacts']==section['n'] for x in section['profiles'].values()))
            self.assertTrue(all(section['profiles'][k]['new_pull']==section['n']
                                for k in ('left_200','right_200','equal_200')))
            self.assertTrue(all(section['profiles'][k]['restored']==section['n']
                                for k in ('right_100','equal_100')))
        large = summary['groups'][run.ID]
        self.assertEqual(large['histories'],1)
        self.assertEqual(large['profiles']['hold']['restored'],0)
        self.assertEqual(large['profiles']['left_100']['restored'],0)
        wrong = deepcopy(rows)
        wrong[run.ID][post.SLOTS[0]]['profiles']['hold']['restored'] = True
        with self.assertRaises(ValueError):
            relief.summarize(wrong)
        rows[run.ID][post.SLOTS[0]]['profiles']['right_100']['max_slip_mm'] = .15
        with self.assertRaises(ValueError):
            relief.summarize(rows)


if __name__=='__main__':
    unittest.main()
