"""Archive-only checks for the Phase 4 handoff."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/analysis'))
import phase4_entry as entry


class Phase4Entry(unittest.TestCase):
    def test_recount_is_reproducible_and_grants_no_qualification(self):
        doc = entry.audit()
        self.assertEqual(doc, entry.read(ROOT/'validation/task/phase4_entry_v1/summary.json'))
        self.assertFalse(doc['q4_authorized'] or doc['p2_screened'] or doc['new_simulations'])
        self.assertEqual(doc['marked_verified'], 4)
        self.assertEqual(doc['near']['supported'], 0)
        result = doc['markerless']
        self.assertEqual((result['episodes'], result['timed']), (256, 1024))
        self.assertLessEqual(result['max_ms'], 200)
        failed = [b for b in result['bands'] if not all(b['gates'].values())]
        self.assertEqual([b['guide_mm'] for b in failed], [.5])
        counts = failed[0]['counts']
        self.assertEqual((counts['partial_clean'], counts['composed_target_partial']), (2, 0))
        self.assertEqual((counts['clean_clean'], counts['clean_unknown'], counts['clean_reference_unavailable']),
                         (23, 9, 9))

    def inputs(self):
        folder = entry.ARCHIVE/'s2q3_development_read_v1'
        return (entry.read(ROOT/'config/learn/s2q3_development_read_v1.json'),
                entry.read(folder/'predictions.json'), entry.read(folder/'decision.json'),
                [.0001, .0005, .0015, None])

    def test_duplicate_episode_is_not_fresh_evidence(self):
        inputs = self.inputs()
        inputs[1]['rows'][-1] = inputs[1]['rows'][0]
        with self.assertRaisesRegex(ValueError, 'episode mismatch'):
            entry.recount(*inputs)

    def test_replaced_row_and_altered_certificate_are_rejected(self):
        inputs = self.inputs()
        rows = inputs[2]['rows']
        saved, rows[-1] = rows[-1], rows[0]
        with self.assertRaisesRegex(ValueError, 'duplicate row'):
            entry.recount(*inputs)
        rows[-1] = saved
        frame = inputs[1]['rows'][0]['frames'][-1]
        frame['certificate'] = not frame['certificate']
        with self.assertRaisesRegex(ValueError, 'locked call differs'):
            entry.recount(*inputs)

    def test_no_implicit_qualification_from_insufficient_pairs(self):
        inputs = self.inputs()
        inputs[2]['matched']['1'] = 1
        with self.assertRaisesRegex(ValueError, 'coverage inconclusive'):
            entry.recount(*inputs)

    def test_source_drift_stops_replay(self):
        with self.assertRaisesRegex(ValueError, 'input drift'):
            entry.verify_files({'scripts/analysis/phase4_entry.py': '0'*64})


if __name__ == '__main__':
    unittest.main()
