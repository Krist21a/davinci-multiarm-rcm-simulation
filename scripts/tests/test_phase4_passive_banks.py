"""Topological uncertainty, passive-only support and measured motion controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_passive_joint_audit as audit
from phase4_passive_joint_audit import HOME,ROOT,read,sha,eye


class BankTests(unittest.TestCase):
    def test_seven_matches_frozen_model_and_other_lengths_move_the_tip(self):
        self.assertTrue(np.array_equal(eye.influence(7),eye.bank.influence(0,13)))
        self.assertEqual(eye.estimate([.04,-.06],[-.2,.3],7),
                         eye.bank.estimate([.04,-.06],[-.2,.3],.87,'extended'))
        for t in eye.LENGTHS:
            h = eye.influence(t)
            self.assertFalse(h.flags.writeable)
            self.assertTrue(np.allclose(h.sum(2),1.))
            self.assertGreaterEqual(h.min(),-1.e-10)
            v = eye.estimate([.02,-.02],[.02,.02],t)
            self.assertTrue(all(abs(x['mm'])<1.e-9 for x in v.values()))
        self.assertFalse(np.allclose(eye.influence(7),eye.influence(8)))
        self.assertFalse(np.allclose(eye.influence(8),eye.influence(9)))
        with self.assertRaises(Exception):
            eye.influence(10)

    def test_every_length_channel_and_scale_required(self):
        s = read(HOME/audit.ID/'scores.json')
        fits = s['targets']['probe_2_0']['family']['fits']
        self.assertTrue(eye.passive(fits))
        for a in eye.SCALES:
            for c in eye.CHANNELS:
                for t in ('7','8','9'):
                    v = deepcopy(fits)
                    del v[a][c][t]
                    self.assertFalse(eye.passive(v))
                    for key,value in [('left',dict(action='would_pull',mm=.121)),('right',dict(mad=.151)),
                                      ('full',dict(action='overstretch_veto',mm=-.121))]:
                        v = deepcopy(fits)
                        v[a][c][t][key].update(value)
                        self.assertFalse(eye.passive(v))

    def test_terminal_visibility_is_not_a_release_token(self):
        s = read(HOME/audit.ID/'scores.json')['targets']['probe_3_0']['family']
        axes = dict.fromkeys(('front_m','u','v','length_mm','half_mm'),0.)
        pair = dict(view=dict(uncertainty=dict(labels=deepcopy(s['labels']))),bank={})
        bands = {k:dict(summary=v) for k,v in s['bands'].items()}
        with (patch.object(eye.bank.aperture,'observe',return_value=dict(bands=bands)),
              patch.object(eye,'family',return_value=s['fits'])):
            q = eye.compare(pair,None,axes)
            self.assertTrue(q['accepted'])
            self.assertFalse(q['authority'] or q['bands']['terminal']['visible'])
            for k in ('near','middle','beyond'):
                bands[k]['summary']['visible'] ^= True
                self.assertFalse(eye.compare(pair,None,axes)['accepted'])
                bands[k]['summary']['visible'] ^= True
            for k in s['labels']:
                pair['view']['uncertainty']['labels'] = dict(s['labels'],**{k:'inward'})
                self.assertFalse(eye.compare(pair,None,axes)['accepted'])

    def test_joint_screen_keeps_all_missing_views_and_recovery_counterexample(self):
        p = HOME/audit.ID
        self.assertEqual(sha(p/'summary.json'),'34fb61993f4b8fcc7a2a9222faf5be5cf188daad8a2223972d536b5a47d10d35')
        plan = read(p/'start.json')
        s = read(p/'summary.json')
        self.assertEqual(s['scores'],sha(p/'scores.json'))
        self.assertEqual(s['lock'],sha(p/'lock.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        for k,digest in plan['inputs'].items():
            self.assertEqual(sha(ROOT/k),digest)
        rows = read(p/'scores.json')
        summary = audit.summarize(rows,plan)
        self.assertEqual(summary,{k:s[k] for k in summary})
        self.assertTrue(s['screen'])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual([s[k] for k in ('controls','wide','pull','local_misses','joint','misses',
                                         'targets','supported','material')],[113,94,50,1,0,0,2,2,1])
        q = rows['controls'][audit.trial.ID]['probe_1_0']['recovery_1']
        self.assertTrue(q['local'] and q['pull'])
        self.assertIs(q['stable'],False)
        q.update(stable=True,joint=True)
        self.assertFalse(audit.summarize(rows,plan)['screen'])
        del rows['controls'][audit.trial.ID]['probe_1_0']['recovery_1']
        with self.assertRaises(Exception):
            audit.summarize(rows,plan)


if __name__=='__main__':
    unittest.main()
