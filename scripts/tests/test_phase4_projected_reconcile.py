"""The post-publication audit must reject stale histories and contradictory receipts."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_projected_reconcile as audit

VISION = audit.MODELS.optics


def frames():
    models = audit.read(audit.CALIBRATION)['models']
    rows = []
    prev = None
    for i,p in enumerate((0,3,5,7,9)):
        now = [float((i*3+k)%8)-3.5 for k in range(16)]
        values = {k:VISION.probability(model,VISION.descriptor(now,prev,k)) if i else None
                  for k,model in models.items()}
        obs = dict(bound=True,digest=str(i),initial=i==0,previous_supported=i>=2,features=now,
                   wall='FULL' if i else 'UNCUT',prefix=p,probabilities=values)
        rows.append(dict(optical=obs,ms=80.,late=False))
        prev = now
    return rows,models


class RespectPublication(unittest.TestCase):
    def test_in_progress_files_are_never_read(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            driver = base/audit.batch.RUN_ID
            driver.mkdir()
            (driver/'events.jsonl').write_text(
                '{"part":"evaluation","action":"audit","phase":"started"}\n'
                '{"part":"evaluation","action":"gate","passed":true',encoding='utf8')
            with patch.object(audit,'read') as read,patch.object(audit,'sha') as sha:
                with self.assertRaisesRegex(ValueError,'no completed gate'):
                    audit.reconcile(base,'evaluation')
                read.assert_not_called()
                sha.assert_not_called()

    def test_no_reused_first_shutter_or_unrelated_history(self):
        rows,models = frames()
        self.assertEqual(audit.replay_scores(rows,models,set()),8)
        with self.assertRaisesRegex(ValueError,'reused'):
            audit.replay_scores(rows,models,{'0'})
        rows[2]['optical']['previous_supported'] = False
        with self.assertRaisesRegex(ValueError,'previous'):
            audit.replay_scores(rows,models,set())

    def test_wrong_previous_frame_changes_the_combined_probability(self):
        rows,models = frames()
        x = rows[-1]['optical']
        q = VISION.descriptor(x['features'],rows[-3]['optical']['features'],'previous_current')
        x['probabilities']['previous_current'] = VISION.probability(models['previous_current'],q)
        with self.assertRaisesRegex(ValueError,'probability mismatch'):
            audit.replay_scores(rows,models,set())

    def test_no_candidate_if_unbound_or_late(self):
        rows,models = frames()
        item = rows[-1]['optical']
        item.update(VISION.UNKNOWN)
        item['bound'] = False
        self.assertEqual(audit.replay_scores(rows,models,set()),6)
        item['candidate'] = True
        with self.assertRaisesRegex(ValueError,'unavailable'):
            audit.replay_scores(rows,models,set())
        item['bound'] = True
        rows[-1].update(ms=200.01,late=True)
        with self.assertRaisesRegex(ValueError,'unavailable'):
            audit.replay_scores(rows,models,set())

    def test_nonfinite_or_truncated_features_are_refused(self):
        rows,models = frames()
        for vector in ([],[0.]*15,[float('nan')]*16):
            broken = deepcopy(rows)
            broken[-1]['optical']['features'] = vector
            with self.assertRaisesRegex(ValueError,'contour'):
                audit.replay_scores(broken,models,set())


class IndependentEvidence(unittest.TestCase):
    def test_partial_label_is_bound_to_its_actual_damage_and_both_grasps(self):
        support = dict(steps=672,triggers=[])
        for key,limit in dict(retained=3,min_deep_nodes=2,min_deepest_mm=2.5,transport_mm=.16).items():
            support[key] = dict(psm1=limit,psm3=limit)
        item = dict(damage=dict(prefix_rows=8,farthest_row_end=8,farthest_partial_row_end=9),
                    actual='PARTIAL',reviews=[dict(actual=['PARTIAL',8])],support=support)
        self.assertEqual(audit.physical(item),'PARTIAL')
        with self.assertRaisesRegex(ValueError,'damage'):
            audit.physical(dict(item,actual='FULL'))
        support['min_deep_nodes']['psm3'] = 1
        with self.assertRaisesRegex(ValueError,'grip'):
            audit.physical(item)

    def test_history_and_same_view_must_accompany_a_close_pair(self):
        first = dict(actual='PARTIAL',preclose_fk_m=[0.,0.,0.],through_three_sha256='common')
        second = dict(first,actual='FULL',preclose_fk_m=[.00014,0.,0.])
        pair = dict(history=True,views=True,opposite=True,matched=True,fk_mm=.14)
        self.assertTrue(audit.paired([first,second],pair))
        for bad in (dict(pair,views=False),dict(pair,fk_mm=.16),dict(pair,history=False)):
            with self.assertRaises(ValueError):
                audit.paired([first,second],bad)
        with self.assertRaises(ValueError):
            audit.paired([first,dict(second,through_three_sha256='different')],pair)


if __name__=='__main__':
    unittest.main()
