"""Exercise the narrow waiver and the paired score without touching split data."""
import unittest
from unittest.mock import patch

import run_s1c_dcal_v4_2_authorized as run


class AuthorizedDcal(unittest.TestCase):
    def checks(self):
        return dict(passed=False,checks={k:dict(inherited={'blocked':True},coverage_not_worse=True,
            p50_not_worse=k!=run.DOMAIN,outlier_rate_not_worse=True,zero_first_stalls=True,strict_gain=True)
            for k in run.base.DOMAINS})

    def test_waiver_is_not_a_global_override(self):
        run.require_exact_exception(self.checks())
        for k,item in (('hd_stream_rgbd','p50_not_worse'),(run.DOMAIN,'zero_first_stalls'),
                       (run.DOMAIN,'coverage_not_worse')):
            r = self.checks()
            r['checks'][k][item] = False
            with self.assertRaises(PermissionError):
                run.require_exact_exception(r)
        r = self.checks()
        r['checks'][run.DOMAIN]['inherited']['blocked'] = False
        with self.assertRaises(PermissionError):
            run.require_exact_exception(r)

    def test_existing_or_denied_run_cannot_open_manifest(self):
        with patch.object(run.study,'DEST') as dest, patch.object(run,'authorize',side_effect=PermissionError) as auth, \
             patch.object(run.data,'split_manifest') as manifest:
            dest.exists.return_value = True
            with self.assertRaises(FileExistsError):
                run.main()
            auth.assert_not_called()
            dest.exists.return_value = False
            with self.assertRaises(PermissionError):
                run.main()
            manifest.assert_not_called()

    def test_pair_by_key_not_offset_or_survivorship(self):
        a = dict(index=1,frame='a',accepted=True,reason='ok',loaded=True,visibility='coarse_clear',error_m=.001)
        b = dict(a,frame='b',accepted=False,reason='silhouette_iou',error_m=None)
        now = [dict(a,frame='b'),dict(a,error_m=.0005)]
        result = run.compare_cohort([a,b],now)
        self.assertEqual(result['reason_transitions']['silhouette_iou -> ok'],1)
        self.assertEqual(result['common_accepted_clear_tcp_mm']['v42_minus_v41']['p50'],-.5)
        self.assertEqual(result['common_accepted_clear_tcp_mm']['v42']['n'],1)
        for bad in ([a,a],[a,dict(b,visibility='depth_blocked')],[b]):
            with self.assertRaises(ValueError):
                run.compare_cohort([a,b],bad)
