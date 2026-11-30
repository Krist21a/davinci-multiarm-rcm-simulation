"""Adversarial denominator and abstention cases, without reading study data."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
from stage1_dval_metrics_v1 import ambiguity, conformal_coverage, slit_summary, target, trajectory


class FrozenGateScores(unittest.TestCase):
    def test_one_miss_fails_entire_episode_and_empty_is_not_success(self):
        hit = dict(loaded=True,truth_m=.008,s_m=.007,interval_m=[.006,.008])
        miss = dict(hit,truth_m=.010)
        abstain = dict(hit,s_m=None,interval_m=None)
        a,b,c = (trajectory(fs) for fs in ([hit,abstain],[hit,miss],[abstain]))
        score = conformal_coverage([a,b,c])
        self.assertEqual((score['effective'],score['abstained'],score['coverage']),(2,1,.5))
        self.assertIsNone(conformal_coverage([c])['pass_ge_0p90'])

    def test_non_certifying_interval_is_not_an_abstention_in_g6(self):
        self.assertFalse(target([.008,.010],True))
        self.assertEqual(ambiguity([.008,.010]),'interval_excludes_at_least_one_state')
        self.assertEqual(ambiguity([.007,.010]),'interval_spanning_7mm_and_10mm')
        self.assertEqual(ambiguity(None),'ABSTAIN')
        self.assertTrue(target([.009,.010],True))
        self.assertFalse(target([.009,.010],False))

    def test_chord_without_slit_counts_but_missing_station_does_not(self):
        row = dict(loaded=True,truth_m=0.,s_m=None,interval_m=None,reason='no_aperture',aperture_supported=False,
                   closed_eligible=True,stationary_hold=True,chord_errors_m={'0':.0004})
        fs = [row,dict(row,chord_errors_m={})]
        ep = dict(guide_band_m=.0005,frames=fs,**trajectory(fs))
        d = slit_summary([ep],True)
        c = d['G5']['stationary_hold']
        self.assertEqual((c['eligible_frames'],c['observed_frames'],c['possible_stations'],c['observed_stations']),(2,1,10,1))
        self.assertFalse(c['pass_median_lt_0p25mm'])
        self.assertIsNone(d['G4']['coverage'])
