"""The proposed development split is by physical family, never by exposure."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'learn'))
import phase4_families as dev


class Families(unittest.TestCase):
    def test_public_registry_and_mechanical_separation(self):
        seeds, spans, prior, _ = dev.inventory()
        jobs = dev.matrix(prior)
        self.assertTrue({(165,177),(199,199),(165,199),(199,177)} <= prior)
        self.assertTrue(all(j['preload_um'][1]>=178 for j in jobs))
        self.assertEqual(dev.validate(jobs, seeds, spans, prior),
                         {'train':48, 'calibration':16, 'evaluation':32})
        self.assertEqual(len({tuple(j['preload_um']) for j in jobs}), 96)
        self.assertEqual(len([j for j in jobs if j['split']=='evaluation' and j['band_m'] is None]), 64)
        for a in range(0, len(jobs), 8):
            for b in range(0, a, 8):
                self.assertGreaterEqual(max(abs(x-y) for x,y in zip(jobs[a]['preload_um'],
                                                                jobs[b]['preload_um'])), 2)

    def test_rejects_duplicate_seeds_mechanics_and_split_leaks(self):
        jobs = dev.matrix(set())
        for k in ('seed', 'split', 'band_m', 'preload_um'):
            changed = deepcopy(jobs)
            changed[0][k] = changed[10][k]
            with self.assertRaises(ValueError):
                dev.validate(changed, set(), [], set())
        with self.assertRaises(ValueError):
            dev.validate(jobs, {dev.BASE+3}, [], set())
        with self.assertRaises(ValueError):
            dev.validate(jobs, set(), [(dev.BASE-100, dev.BASE+1)], set())


if __name__ == '__main__':
    unittest.main()
