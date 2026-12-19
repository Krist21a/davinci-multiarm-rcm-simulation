"""Reproduce the post-third mechanical challenge without granting controller authority."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','tests','analysis','vision','learn','build')]
import phase4_third_challenge as study
from phase4_third_challenge import read,sha,HOME


class ThirdChallenge(unittest.TestCase):
    def test_two_tick_motion_and_opposing_jaws(self):
        start = np.stack([np.eye(3,4)]*2)
        start[1,0,-1] = .016
        u = np.array([1.,0.,0.])
        for mode,direction in study.DIRECTIONS.items():
            poses = study.stimulus(start,u,mode)
            self.assertEqual(poses.shape,(12,2,3,4))
            np.testing.assert_array_equal(poses[::2],poses[1::2])
            np.testing.assert_allclose(poses[-1,:,:,3]-start[:,:,3],.00015*np.outer(direction,u),atol=1e-15)
            steps = np.diff(poses,axis=0,prepend=start[None])
            self.assertLessEqual(np.max(np.abs(steps)),.000025+1.e-15)
            np.testing.assert_array_equal(steps[:,:,:,:3],0.)
        with self.assertRaisesRegex(ValueError,'invalid transverse'):
            study.stimulus(start,-u,'hold')
        self.assertIn('a<24*7',study.adapter())
        self.assertIn('assert(count==14)',study.adapter())
        self.assertIn('a<24*5',study.lab.LUA.read_text(encoding='utf8'))

    def test_contact_stops_exclude_invalid_traces(self):
        value = {k:dict(mm=0.,mad=0.,action='in_band') for k in study.STATIONS}
        state = {k:dict(deep=2,retained=[1,2,3],drift_mm=.03) for k in study.ARMS}
        row = dict(step=1,spans=value,alarms=['psm1:weak'],torn=False,**state)
        row['psm1']['deep'] -= 1
        raw = dict(trace=[row],maximum_error_mm=None)
        self.assertEqual(study.measure(raw,'left_out')['steps'],1)
        with self.assertRaisesRegex(ValueError,'unverified baseline'):
            study.measure(raw,'hold')
        row['alarms'] = []
        with self.assertRaisesRegex(ValueError,'truncated motion'):
            study.measure(raw,'left_in')
        raw['trace'] = [dict(row,step=i+1) for i in range(12)]
        with self.assertRaisesRegex(ValueError,'unreported stop'):
            study.measure(raw,'left_in')

    def test_sealed_bilateral_response_and_alarm_exclusion(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'start.json'),'45750bb5d3a148b883dae91b180c505413607ae70c2a1f7c25f6fca69098ce93')
        self.assertEqual(sha(p/'lock.json'),'eb2dafc84d7b8d6c412d1e7f0e20109bd41e62680eaf1a19540266308c05c582')
        self.assertEqual(sha(p/'summary.json'),'34f4458982b57127e874be91227783bea728c2e03f82d462836808829be76181')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        spec = study.plan()
        self.assertEqual(spec,read(p/'start.json'))
        rows = read(p/'scores.json')
        s = study.summarize(rows,spec)
        self.assertEqual(dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')),read(p/'summary.json'))
        self.assertEqual((s['comparisons'],s['origins']),(35,4))
        self.assertFalse(s['authority'] or s['new_trials'] or s['qualification'])
        self.assertEqual(s['eligible'],['left_out','right_out','both_out'])
        for mode in ('left_in','right_in','both_in'):
            self.assertEqual(s['profiles'][mode]['matched'],dict(left=0,right=0,full=5))
            for case in rows.values():
                g = case['profiles'][mode]['spans']
                self.assertEqual([g[k]['action'] for k in study.STATIONS],['in_band','in_band','would_pull'])
        profiles = next(iter(rows.values()))['profiles']
        profiles['left_out']['alarms'] = ['psm1:weak']
        self.assertNotIn('left_out',study.summarize(rows,spec)['eligible'])
        profiles.pop('both_in')
        with self.assertRaisesRegex(ValueError,'missing contrast'):
            study.summarize(rows,spec)
