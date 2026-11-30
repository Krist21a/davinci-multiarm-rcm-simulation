"""Synthetic release checks; no study samples, model loads, or actual split reservations."""
import os
import unittest

import run_s1b_v4_1_authorized as run


class Authorization(unittest.TestCase):
    def test_global_coverage_waiver_is_not_a_four_domain_waiver(self):
        def summary(n,p):
            return dict(episodes=16,frames=271,uncut=dict(frames=168,aperture_fp=0,finite_length_fp=0),
                uncut_loaded=dict(frames=76),uncut_sheet=dict(frames=152),episode_max_error_mm=dict(n=n,p50=p),
                stationary_hold=dict(error_mm=dict(n=3,p50=.1)),closed_eligible=dict(error_mm=dict(n=8,p50=.2)))
        new = {k:summary(n,.75) for k,n in run.EXPECTED_N.items()}
        old = {k:summary(13,1.) for k in new}
        self.assertEqual(run.waiver(new,old)['observed'],14)
        new['hd_stream_rgbd']['episode_max_error_mm']['n'] = 14
        with self.assertRaises(PermissionError):
            run.waiver(new,old)
        new['hd_stream_rgbd'] = summary(16,.75)
        new['main_stream_rgb_fk']['uncut']['aperture_fp'] = 1
        with self.assertRaises(PermissionError):
            run.waiver(new,old)

    def test_only_loaded_uncut_target_blocks_beyond_required_calibration_counts(self):
        domains = {k:run.base.legacy.err.conformal([.001]*(30 if k=='main_stream_rgbd' else 19))
                   for k in run.base.DOMAINS}
        score = {k:{'G3':{'uncut_loaded':dict(frames=50,aperture_fp=1,finite_length_fp=1,false_targets=0)}} for k in domains}
        self.assertTrue(run.base.passed(run.release_checks(domains,score)))
        score['hd_stream_rgbd']['G3']['uncut_loaded']['false_targets'] = 1
        self.assertFalse(run.base.passed(run.release_checks(domains,score)))
        score['hd_stream_rgbd']['G3']['uncut_loaded']['false_targets'] = 0
        domains['main_stream_rgbd'] = run.base.legacy.err.conformal([.001]*29)
        self.assertFalse(run.base.passed(run.release_checks(domains,score)))
        domains['main_stream_rgbd'] = run.base.legacy.err.conformal([.001]*30)
        domains['main_stream_rgb_fk'] = run.base.legacy.err.conformal([.001]*18)
        self.assertFalse(run.base.passed(run.release_checks(domains,score)))

    def test_raw_splits_locked_until_reservation_and_always_read_only(self):
        lock = run.SplitLock()
        for path in ('D_cal/ep00000.json','D_val/ep00000.json','H1_holdout/never.npz'):
            with self.assertRaises(PermissionError):
                lock('open',(path,'rb',os.O_RDONLY))
        lock.active = 'd_cal'
        lock('open',('D_cal/ep00000.json','rb',os.O_RDONLY))
        with self.assertRaises(PermissionError):
            lock('open',('D_cal/ep00000.json','wb',os.O_WRONLY))
        with self.assertRaises(PermissionError):
            lock('os.scandir',('D_val',))


if __name__=='__main__':
    unittest.main()
