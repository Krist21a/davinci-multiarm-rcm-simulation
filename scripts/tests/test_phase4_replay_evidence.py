"""Portable replay receipts, incompatibility checks and shutter provenance."""
from pathlib import Path
from hashlib import sha256
import json
import unittest


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT/'validation/task'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


class NativeReplays(unittest.TestCase):
    def test_optional_kernels_preserve_every_traced_quantity(self):
        for stage in ('phase4_projection_v1','phase4_snapshot_v1','phase4_height_v1'):
            d = EVIDENCE/stage
            if (d/'registration.json').exists():
                spec = read(d/'registration.json')
                result = read(d/'summary.json')
                self.assertTrue(result['exact'])
                self.assertEqual(result['registration_sha256'],digest(d/'registration.json'))
                for k,pin in spec['sources'].items():
                    self.assertEqual(pin,digest(ROOT/k),k)
            live = read(d/'live.json')
            self.assertTrue(live['exact'])
            self.assertEqual(live['new_samples'],0)
            self.assertEqual({x['name'] for x in live['comparisons']},
                             {'probe_0_0','probe_1_0','probe_2_1','probe_3_1'})
            for row in live['comparisons']:
                self.assertEqual(row['steps'],672)
                self.assertTrue(row['matched'] and all(row['gates'].values()))
                self.assertTrue({'nodes','tcp','captures','scoring_sidecars','rcm','tissue','monitor',
                                 'tracking','moves','decisions','final_sha256'}<=row['gates'].keys())

    def test_reference_failure_cannot_supply_a_permit(self):
        for stage in ('phase4_tilt_transfer_v1','phase4_film_pairs_v1'):
            root = EVIDENCE/stage
            lock = read(root/'lock.json')
            self.assertEqual(lock['registration'],digest(root/'registration.json'))
            self.assertEqual(lock['predictions'],digest(root/'read.json'))
            result = read(root/'summary.json')
            self.assertFalse(result['passed'])
            self.assertEqual(result['lock'],digest(root/'lock.json'))
            pred = read(root/'read.json')
            for branch in ('primary','control'):
                for row in pred['rows'].values():
                    seq = row[branch]
                    self.assertEqual(len(seq),5)
                    self.assertFalse(seq[0]['committed'])
                    self.assertTrue(all(not x['certificate'] for x in seq))
                    self.assertTrue(all(x['reply']['action']=='stale' for x in seq[1:]))

    def test_film_keeps_edges_and_measured_compression(self):
        d = EVIDENCE/'phase4_film_uncut_v1'
        report = read(d/'summary.json')
        self.assertTrue(report['passed'])
        self.assertEqual(len(report['pairs']),2)
        for pair in report['pairs']:
            self.assertTrue(pair['same'])
            a,b = pair['control'],pair['film']
            self.assertEqual(a['trace_sha256'],b['trace_sha256'])
            self.assertEqual(a['support'],b['support'])
            self.assertEqual(b['support']['steps'],278)
            self.assertEqual(b['dead'],0)
            self.assertLessEqual(max(b['columns']['psm1']),5)
            self.assertGreaterEqual(min(b['columns']['psm3']),18)
            self.assertGreaterEqual(min(b['support']['min_deep_nodes'].values()),2)
            self.assertGreaterEqual(min(b['support']['retained'].values()),3)


if __name__=='__main__':
    unittest.main()
