"""Both neighborhood centers and every perturbed pose retain the original physical gates."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import run_phase4_station_offsets as trial
from run_phase4_station_offsets import read,sha,SLOTS,sweep,audit


class StationOffsets(unittest.TestCase):
    def test_preregistered_axes_controls_and_unchanged_gates(self):
        cfg = read(trial.SPEC)
        base = read(sweep.SPEC)
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        old = read(trial.OLD/'observer/summary.json')
        self.assertEqual(sha(trial.OLD/'observer/summary.json'),cfg['comparison'])
        self.assertTrue(old['physical'])
        self.assertFalse(old['passed'])
        self.assertEqual(old['stations'][14]['near'],13)
        self.assertEqual(old['stations'][5]['paired'],3)
        self.assertEqual([cfg['poses'][j] for j in (0,1,9)],[base['poses'][j] for j in (0,14,5)])
        for k,v in base.items():
            if k not in ('id','poses','seed_base'):
                self.assertEqual(cfg[k],v)
        self.assertEqual(len(set(map(tuple,cfg['poses']))),16)
        for i in range(2,16):
            if i!=9:
                origin = cfg['poses'][1 if i<9 else 9]
                self.assertEqual(sum(a!=b for a,b in zip(origin,cfg['poses'][i])),1)
        self.assertGreaterEqual(cfg['seed_base'],base['seed_base']+len(SLOTS))

    def test_identical_scoring_across_all_stations(self):
        folder = trial.HOME/trial.ID
        out = folder/'observer'
        batch,files = read(folder/'registration.json'),read(folder/'lock.json')
        start,lock,proof,scores,report = [read(out/(n+'.json')) for n in
                                         ('start','lock','physical','scores','summary')]
        self.assertEqual(batch['sweep'],read(trial.SPEC))
        self.assertEqual(batch['sweep'],start['plan'])
        self.assertEqual(batch['closed_commands'],read(trial.OLD/'registration.json')['closed_commands'])
        self.assertEqual(sha(folder/'registration.json'),files['registration.json'])
        self.assertEqual(sha(folder/'lock.json'),start['lock'])
        self.assertEqual(start['registration'],files['registration.json'])
        self.assertEqual(sha(out/'start.json'),lock['start'])
        self.assertEqual(sha(out/'lock.json'),report['lock'])
        self.assertEqual(sha(out/'scores.json'),report['scores'])
        self.assertEqual(sha(out/'physical.json'),report['mechanics'])
        self.assertEqual(list(lock['files']),[n+'.json' for n in SLOTS])
        for collection in (start['sources'],batch['acquisition_sources']):
            for k,v in collection.items():
                self.assertEqual(sha(ROOT/k),v,k)
        for key,val in audit.summarize(start['plan']['poses'],scores,proof['passed']).items():
            self.assertEqual(report[key],val)
        for name,item in proof['records'].items():
            if item['passed']:
                self.assertEqual(item['support']['steps'],207)
                self.assertEqual(sum(k.startswith(name+'/sweep/') for k in files),144)
                self.assertTrue(all(r['exact'] for r in item['exact'].values()))
                self.assertTrue(item['camera']['stable'] and item['healthy'] and item['intact'])
                self.assertTrue(item['anchored'] and all(item['matching'].values()))
        self.assertFalse(report['online'] or report['authority'] or report['qualification'] or report['new_families'])


if __name__=='__main__':
    unittest.main()
