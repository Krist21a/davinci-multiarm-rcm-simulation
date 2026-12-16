"""The proposed development split is by physical family, never by exposure."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'learn'))
import phase4_families as dev
import phase4_seed_ledger as ledger
import phase4_numeric_ranges as streams


class RegisteredTree(type(dev.ROOT)):
    """Read the original public source set by name. Every byte is checked against its receipt."""
    def walk(self):
        dev.require(self==dev.ROOT/'config','unexpected source directory')
        folders = {}
        for key in ledger.read(streams.HISTORY/'schedule.json')['sources']:
            path = dev.ROOT/key
            dev.require(path.is_relative_to(self),'non-public path')
            folders.setdefault(path.parent,[]).append(path.name)
        for folder,names in sorted(folders.items()):
            yield folder,[],sorted(names)


class Families(unittest.TestCase):
    def test_public_registry_and_mechanical_separation(self):
        # Reproduce registration with the exact public inputs available at that time.
        self.assertEqual(ledger.digest(streams.HISTORY/'schedule.json'),streams.HISTORIC)
        schedule = ledger.read(streams.HISTORY/'schedule.json')
        with patch.object(dev,'ROOT',RegisteredTree(dev.ROOT)):
            seeds,spans,prior,files = dev.inventory()
        self.assertEqual(files,schedule['sources'])
        self.assertEqual((len(seeds),len(spans),len(prior)),
                         (schedule['checked_seeds'],schedule['spans'],schedule['prior_preloads']))
        jobs = dev.matrix(prior)
        self.assertEqual(jobs,schedule['jobs'])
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

    def test_live_registry_rejects_reuse_and_bounds_the_historic_conflict(self):
        seeds,spans,prior,files = ledger.inventory()
        jobs = dev.matrix(prior)
        self.assertEqual(jobs,ledger.read(streams.HISTORY/'schedule.json')['jobs'])
        with self.assertRaisesRegex(ValueError,'reused seed'):
            dev.validate(jobs,seeds,spans,prior)
        collision = streams.quarantine()
        self.assertFalse(collision['independent'] or collision['qualification'])
        reserved = {j['seed'] for j in jobs}
        conflict = collision['occupied']
        self.assertEqual(reserved & seeds,{conflict[0]})
        overlaps = [(a,b) for a,b in spans if a<dev.BASE+768 and b>dev.BASE]
        self.assertEqual(overlaps,[(conflict[0],conflict[-1]+1)])
        explicit = streams.explicit(files)
        self.assertEqual([k for k,(a,b) in explicit.items() if a<dev.BASE+768 and b>dev.BASE],
                         ['config/learn/phase4_narrow_development_v1.json'])
        with self.assertRaisesRegex(ValueError,'overlapping explicit range'):
            streams.check_registration(streams.REVIEW_SPEC)

    def test_exact_coverage_replaces_only_documented_reservations(self):
        old, reservations, previous, files = dev.inventory()
        self.assertIn((4149520, 4150032), reservations)
        with self.assertRaisesRegex(ValueError, 'reused seed'):
            dev.validate(dev.matrix(previous), old, reservations, previous)
        seeds, spans, prior, sources = ledger.reconcile(ledger.read(ledger.LEDGER),dev.inventory())
        self.assertEqual((prior, sources), (previous, files))
        expected = [(4149100, 8), (4149300, 8), (4149400, 4),
                    (4149500, 1), (4149510, 1), (4149520, 2)]
        occupied = {s for base, n in expected for s in range(base, base+n)}
        self.assertEqual(len(occupied), 24)
        self.assertEqual(seeds, old | occupied)
        for base, n in expected:
            if n > 1:
                reservations.remove((base, base+512))
            reservations.append((base, base+n))
        self.assertCountEqual(spans, reservations)
        seeds, spans, prior, sources = ledger.inventory()
        reservations.remove((4149640,4150152))
        reservations.append((4149640,4149680))
        reservations.remove((4149720,4150232))
        streams = [(4149700,4149708),(4149710,4149718),(4149720,4149724)]
        reservations.extend(streams)
        self.assertCountEqual(spans,reservations)
        paired = {s for a,b in streams for s in range(a,b)}
        self.assertEqual(seeds,old | occupied | set(range(4149640,4149680)) | paired)
        self.assertEqual((prior,sources),(previous,files))
        for a, b in [(dev.BASE-1, dev.BASE+1), (dev.BASE+767, dev.BASE+768)]:
            with self.assertRaisesRegex(ValueError, 'reused seed'):
                dev.validate(dev.matrix(prior), seeds, spans+[(a, b)], prior)

    def test_paired_streams_require_all_four_support_receipts_and_no_overlap(self):
        prior = ledger.reconcile(ledger.read(ledger.LEDGER),dev.inventory())
        prior = ledger.shutter_seeds(prior,ledger.read(dev.ROOT/'validation/task/phase4_camera_shutter_v1/pairs.json'))
        seeds,spans,loads,files = prior
        rows = ledger.read(dev.ROOT/'validation/task/phase4_native_support_v1/seed-use.json')
        for change in (lambda r:r.pop(),lambda r:r.reverse(),lambda r:r[0].update(seed=4149723),
                       lambda r:r[2].update(exposures=5),lambda r:r[3].update(run='unbound')):
            variant = deepcopy(rows)
            change(variant)
            with self.assertRaises(ValueError):
                ledger.paired_seeds(prior,variant)
        for seed in (4149707,4149713,4149721,4149723):
            with self.assertRaises(ValueError):
                ledger.paired_seeds((seeds|{seed},spans,loads,files),rows)
            with self.assertRaises(ValueError):
                ledger.paired_seeds((seeds,spans+[(seed,seed+1)],loads,files),rows)
        with self.assertRaises(ValueError):
            ledger.paired_seeds((seeds,spans+[(4149720,4150232)],loads,files),rows)

    def test_shutter_pairs_cannot_erase_overlaps_or_change_the_draws(self):
        earlier = ledger.reconcile(ledger.read(ledger.LEDGER),dev.inventory())
        seeds,spans,prior,files = earlier
        rows = ledger.read(dev.ROOT/'validation/task/phase4_camera_shutter_v1/pairs.json')
        for change in (lambda r:r.pop(),lambda r:r[1].update(seed=r[0]['seed']),
                       lambda r:r[-1].update(role='work'),
                       lambda r:r[3]['readings']['mapped'].update(rng='changed')):
            different = deepcopy(rows)
            change(different)
            with self.assertRaises(ValueError):
                ledger.shutter_seeds(earlier,different)
        for span in ((4149640,4150152),(4149679,4149680),(4149639,4149641)):
            with self.assertRaises(ValueError):
                ledger.shutter_seeds((seeds,spans+[span],prior,files),rows)
        with self.assertRaises(ValueError):
            ledger.shutter_seeds((seeds|{4149679},spans,prior,files),rows)

    def test_bad_certificates_and_competing_reservations_still_fail(self):
        registry = dev.inventory()
        for field, value in [('n', 1), ('start', 'wrong'), ('program', 'wrong'), ('finish', 'wrong')]:
            entries = ledger.read(ledger.LEDGER)
            entries['entry_offset'][field] = value
            with self.assertRaises(ValueError):
                ledger.reconcile(entries, registry)
        for field, value in [('seed', 4149300), ('run', 'wrong'), ('exposures', 0), ('slot', 'view_0')]:
            entries = ledger.read(ledger.LEDGER)
            entries['entry_offset']['records'][-1][field] = value
            with self.assertRaises(ValueError):
                ledger.reconcile(entries, registry)
        for span in [(4149520, 4150032), (4149521, 4149522)]:
            seeds, spans, prior, files = registry
            with self.assertRaises(ValueError):
                ledger.reconcile(ledger.read(ledger.LEDGER), (seeds, spans+[span], prior, files))
        with self.assertRaises(ValueError):
            ledger.reconcile(ledger.read(ledger.LEDGER), (seeds | {4149521}, spans, prior, files))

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
