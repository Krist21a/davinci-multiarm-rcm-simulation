"""First-shot transfer of closed-blade ranging to the other unconfined station."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_sag_transfer as transfer
from phase4_sag_transfer import run,sag,check,read,sha


class TransferContract(unittest.TestCase):
    def test_two_workspaces_remain_distinct(self):
        self.assertNotEqual(sag.OUT,transfer.OUT)
        self.assertNotEqual(sag.SLOT,transfer.SLOT)
        self.assertNotEqual(run.SPEC,run.original.SPEC)
        old = sag.OUT,sag.SLOT,run.original.SPEC,transfer.readers.setup
        with self.assertRaisesRegex(ValueError,'stop'):
            with transfer.layout():
                self.assertEqual(sag.SLOT,'view_7')
                self.assertEqual(sag.FOLDER,transfer.OUT/'view_7')
                self.assertEqual(run.original.plan(),read(run.SPEC))
                self.assertEqual(transfer.readers.SLOTS,['view_7'])
                self.assertEqual(transfer.readers.OUT,transfer.OUT)
                self.assertIs(transfer.readers.setup,transfer.setup)
                raise ValueError('stop')
        self.assertEqual(old,(sag.OUT,sag.SLOT,run.original.SPEC,transfer.readers.setup))

    def test_frozen_ranging_and_preload(self):
        spec = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(sha(check.CAL),spec['depth'])
        self.assertEqual(sha(check.HOME/'summary.json'),spec['range'])
        self.assertEqual(sha(transfer.bent.HOME/'estimates/summary.json'),spec['curve'])
        self.assertEqual(sha(sag.trial.HOME/'estimates/summary.json'),spec['deflection'])
        self.assertNotEqual(spec['seed'],sag.trial.plan()['seed'])
        old = read(sag.trial.HOME/'start.json')
        self.assertNotEqual(spec['preload'],old['preload'])
        for key in ('steps_um','settle','ticks_per_ramp','large_mm','qualification_plan','reference'):
            self.assertEqual(spec[key],old['protocol'][key])

    def test_unknowns_and_short_runs_stay_in_the_denominator(self):
        rows = []
        for i,(key,d) in enumerate(zip(sag.KEYS,read(run.SPEC)['steps_um'],strict=True)):
            rows.append(dict(key=key,command_um=d,sha256=str(i),angle=dict(ms=38.,state='compatible',
                             solver_ok=True,ok=True),material=dict(target_mm=d*.001),blade_ms=55.,
                             ok=True,compatible=True,original_compatible=True,raw_stage=dict(ok=True),
                             raw=dict(correct=True,tip_mm=.009,target_mm=.017,vector_mm=.02)))
        with transfer.layout():
            self.assertTrue(transfer.summarize(rows)['passed'])
            with self.assertRaises(ValueError):
                transfer.summarize(rows[:-1])
            rows[4].update(ok=False,compatible=False)
            result = transfer.summarize(rows)
            self.assertEqual((result['status'],result['unknown'],result['raw_ok']),('FAIL',1,9))
            self.assertEqual(result['large_ok'],len(result['large'])-1)
            rows[4]['compatible'] = True
            rows[4]['raw']['vector_mm'] = .05
            result = transfer.summarize(rows)
            self.assertEqual((result['false_compatible'],result['raw_false_compatible']),(1,1))
            self.assertFalse(result['passed'])
            for r in rows:
                r['material']['target_mm'] = .15
            self.assertEqual(transfer.summarize(rows)['status'],'INSUFFICIENT_SAG')


if __name__=='__main__':
    unittest.main()
