"""Guard against symmetric loading, incorrect reseat or unsafe preload promotion."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_differential_preload_audit as audit
from phase4_differential_preload_audit import exp,read,sha


class DifferentialPreload(unittest.TestCase):
    def test_unchanged_open_and_first_left_closure(self):
        q = audit.profile()
        np.testing.assert_array_equal(q[:16],exp.original.profile()[:16])
        np.testing.assert_allclose(q[16:18,0],.00975)
        np.testing.assert_allclose(q[16:,1],.00525)
        np.testing.assert_allclose(q[18:24,0],.075)
        np.testing.assert_allclose(q[30:,0],.00725)
        events = [dict(angles=angles,contacts=[[],[]],t=i*.05,
                       tags=[f'a{j}_q{round(v*1e6)}' for j,v in enumerate(angles)])
                  for i,angles in enumerate(q)]
        poses = np.tile(np.eye(3,4),(32,2,1,1))
        audit.validate(events,poses)
        events[16]['angles'][0] = .00725
        with self.assertRaisesRegex(ValueError,'changed entry'):
            audit.validate(events,poses)

    def test_eighth_tick_only(self):
        for k in range(1,8):
            np.testing.assert_allclose(audit.requested(k),.05*((k+1)//2))
        for k in (8,9,127,128):
            np.testing.assert_allclose(audit.requested(k),[.2,.25])
        for k in (0,129,False):
            with self.assertRaisesRegex(ValueError,'preload tick'):
                audit.requested(k)

    def test_decline_changed_input(self):
        arms = dict(psm1=dict(depth_mm=3.45,shift_mm=1.3375,close_rad=.00975),
                    psm3=dict(depth_mm=2.6,shift_mm=3.2125,close_rad=.00775))
        self.assertEqual(exp.final_angles(arms),exp.CLOSURE)
        arms['psm3']['shift_mm'] -= .3
        with self.assertRaisesRegex(ValueError,'original geometry'):
            exp.final_angles(arms)
        with self.assertRaisesRegex(ValueError,'physical attempts'):
            audit.summarize({})

    def test_guarded_preload_receipts_and_separate_predictions(self):
        root = audit.HOME/audit.ID
        self.assertEqual(sha(root/'summary.json'),'ddedfcb2530ff2cab1210ff04003dce611e92d78bdc6cec2e95732ada4b5167d')
        s = read(root/'summary.json')
        self.assertEqual(s['raw'],sha(root/'lock.json'))
        self.assertEqual(audit.plan(s['raw']),read(root/'review.json'))
        self.assertEqual(read(root/'outcomes.json'),dict.fromkeys(audit.SLOTS,'completed'))
        pins = read(root/'lock.json')
        for f in ('outcomes.json','registration.json'):
            self.assertEqual(pins[f],sha(root/f))
        rows = read(root/'scores.json')
        self.assertEqual(s,dict(audit.summarize(rows),review=sha(root/'review.json'),
            scores=sha(root/'scores.json'),predictions=s['predictions'],raw=s['raw']))
        self.assertEqual((s['verified_preloads'],s['released'],len(set(s['preload'].values()))),(4,4,3))
        self.assertEqual((s['predicted_relaxations'],s['live_relaxations'],s['new_cuts']),(4,0,0))
        self.assertFalse(s['qualification'] or s['authority'])
        self.assertLess(s['predicted_max_slip_mm'],.15)
        for k,v in [('load_mm',[.2,.2]),('transfer_mm',[.2,.15]),('minimum_deep',[2,5]),
                    ('retained',[12,1]),('max_drift_mm',[.02,.16])]:
            bad = deepcopy(rows)
            bad[audit.SLOTS[0]]['live']['support'][k] = v
            with self.assertRaisesRegex(ValueError,'invalid preload'):
                audit.summarize(bad)
        bad = deepcopy(rows)
        bad[audit.SLOTS[0]]['projected']['verification']['contacts'] = 315
        with self.assertRaisesRegex(ValueError,'history not reproduced'):
            audit.summarize(bad)
