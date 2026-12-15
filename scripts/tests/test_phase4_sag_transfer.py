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


class SealedTransfer(unittest.TestCase):
    def setUp(self):
        self.root = transfer.HOME
        self.s = read(self.root/'estimates/summary.json')
        self.data = read(self.root/'estimates/scores.json')

    def test_unchanged_images_readers_and_projection(self):
        s = self.s
        self.assertEqual(sha(self.root/'estimates/summary.json'),'ae07651c3123b99b024dc24629fd803a58b159f4426eaf6f6f20bec40df4c9cc')
        self.assertEqual(sha(self.root/'estimates/scores.json'),s['scores'])
        self.assertEqual(sha(self.root/'finish.json'),s['capture'])
        done = read(self.root/'finish.json')
        start = read(self.root/'start.json')
        self.assertEqual(done['start'],sha(self.root/'start.json'))
        self.assertEqual(start['protocol'],read(run.SPEC))
        self.assertEqual(start['preload'],start['protocol']['preload'])
        for name,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        slot = done['slots'][transfer.SLOT]
        self.assertEqual(slot['preload'],start['preload'])
        self.assertEqual(slot['uncut'],slot['final'])
        for name,tag in [('optical','optical'),('estimates','lock')]:
            path = self.root/name
            self.assertEqual(sha(path/'lock.json'),s[tag])
            self.assertEqual(read(path/'lock.json')['start'],sha(path/'start.json'))
            self.assertEqual(list(read(path/'lock.json')['files']),[transfer.SLOT])
        light = read(self.root/'optical/start.json')
        self.assertEqual(light['analysis'],sha(Path(transfer.__file__)))
        self.assertEqual(light['plan'],run.PIN)
        self.assertEqual(light['capture'],s['capture'])
        self.assertEqual(light['range_fit'],sha(check.CAL))
        self.assertEqual(read(self.root/'estimates/start.json'),dict(optical=s['optical']))
        self.assertFalse(s['online'] or s['new_families'] or s['qualification'] or s['closure_authority'])

    def test_one_missing_pose_including_last_large_deflection(self):
        rows = self.data['rows']
        with transfer.layout():
            stats = transfer.summarize(rows)
        self.assertTrue(all(self.s[k]==v for k,v in stats.items()))
        self.assertEqual((stats['n'],stats['raw_ok'],stats['ok'],stats['large_ok']),(9,8,8,5))
        self.assertEqual(stats['large'],sag.KEYS[3:])
        self.assertEqual((stats['status'],stats['false_compatible'],stats['unknown']),('FAIL',0,1))
        self.assertEqual(rows[-1]['raw_stage']['issue'],'refused')
        self.assertEqual(rows[-1]['issue'],'withheld')
        self.assertFalse(rows[-1]['compatible'] or rows[-1]['stage']['ok'])
        self.assertTrue(all(r['angle']['ok'] and r['angle']['state']=='compatible' for r in rows))
        for row in rows[:-1]:
            self.assertTrue(row['ok'] and row['stage']['ok'])
            self.assertLess(row['shift_mm'],.05)
            self.assertLess(row['stage']['error_mm'],.05)
            self.assertLess(max(row['assisted'][k+'_mm'] for k in ('tip','target','vector')),.05)
            self.assertLess(row['raw']['tip_mm'],.05)
            self.assertEqual(row['assisted']['target_mm'],row['raw']['target_mm'])
        stats = self.data['support']
        self.assertEqual((stats['steps'],stats['motion_steps'],stats['settling_steps']),(390,160,72))
        self.assertLessEqual(stats['peak_delta_mm'],.02)
        for arm in sag.ARMS:
            self.assertGreaterEqual(stats[arm]['retained'],3)
            self.assertGreaterEqual(stats[arm]['min_deep_nodes'],2)
            self.assertGreaterEqual(stats[arm]['deepest_mm'],2.5)


if __name__=='__main__':
    unittest.main()
