"""Release-boundary tests using synthetic summaries only; no archive or model access."""
from copy import deepcopy
from unittest import TestCase, mock

import s1c_oracle_probe_v4 as probe


class Isolation(TestCase):
    def fixture(self):
        return {v:dict(clear_all=dict(n=253,identity={'ok':253},plus={'surface_median_bias':203},
                                     minus={'surface_spread':203}),clear_1mm=dict(n=134,identity={'ok':134}),
                       depth_blocked=dict(n=18,identity={'central_foreground':18})) for v in ('main','hd')}

    def test_surface_only_or_alignment_reject_cannot_release(self):
        views = self.fixture()
        self.assertTrue(probe.oracle_decision(views))
        for camera in views:
            bad = deepcopy(views)
            bad[camera]['clear_all']['plus'] = dict(surface_median_bias=202,visible_fraction=51)
            self.assertFalse(probe.oracle_decision(bad))
            bad = deepcopy(views)
            bad[camera]['clear_1mm']['identity'] = dict(ok=110,blade_tip_foreground=24)
            bad[camera]['clear_1mm']['surface_alone'] = {'identity':{'ok':134}}
            self.assertFalse(probe.oracle_decision(bad))

    def test_blocked_and_held_out_denominators(self):
        views = self.fixture()
        views['hd']['depth_blocked']['identity'] = {'ok':1,'central_foreground':17}
        self.assertFalse(probe.oracle_decision(views))
        views = self.fixture()
        views['main']['clear_all']['n'] = 252
        self.assertFalse(probe.oracle_decision(views))
        held = set(probe.EPISODES)
        fit = set(range(320))-held
        self.assertEqual((len(held),len(fit),len(held&fit)),(16,304,0))

    def test_downstream_guard_rechecks_counts_not_just_pass_boolean(self):
        bad = self.fixture()
        bad['main']['clear_all']['identity'] = {'ok':180,'blade_tip_foreground':73}
        proof = dict(registration_sha256='placeholder',passed=True,views=bad)
        with mock.patch.object(probe.io,'read',side_effect=[proof,{'amendment_sha256':probe.SIGNED}]), \
             mock.patch.object(probe.data,'checked',return_value=probe.RELEASE):
            with self.assertRaises(PermissionError):
                probe.require_oracle()
