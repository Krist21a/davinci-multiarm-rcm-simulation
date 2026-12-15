"""Projected study split construction and fail-closed stage transitions."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_projected_batch as batch

q = batch.qualification
dev = batch.development
trial = batch.experiment


class ProjectedStudy(unittest.TestCase):
    def test_frozen_prerequisites(self):
        spec = batch.read(dev.SPEC)
        future = batch.read(q.SPEC)
        self.assertEqual(spec['pilot'],batch.sha(trial.HOME/'summary.json'))
        self.assertEqual(spec['pilot_schedule'],batch.sha(trial.PLAN))
        self.assertEqual(future['pilot_schedule'],spec['pilot_schedule'])
        self.assertEqual(future['unchanged_qualification_rule'],batch.sha(batch.pilot.previous.PLAN))
        self.assertNotEqual(spec['salt'],future['salt'])
        self.assertTrue(batch.read(trial.HOME/'summary.json')['passed'])
        self.assertEqual(batch.PARTS,('train','calibration','evaluation','qualification'))

    def test_declared_design(self):
        spec = batch.read(dev.SPEC)
        groups = dev.design(spec)
        self.assertEqual(batch.sha(dev.PLAN),'ab99618a6114b5d1d7f1508014efe404387a314f3d25a853ee00382ff5402dc9')
        self.assertEqual(batch.sha(q.SPEC),'45f2ba3f6c32eb7d6b4a62f1ec4f27bb66cff10fbc51d2aa6c421d8e938da6b4')
        self.assertEqual(batch.sha(Path(q.__file__)),'ebedfa5feefe10da7062134fef8ceccf7db660323870ffdd1ed4220443d65fda')
        plan = batch.read(dev.PLAN)
        self.assertTrue(all(batch.sha(ROOT/name)==h for name,h in plan['sources'].items()))
        self.assertEqual(plan['groups'],groups)
        self.assertEqual(plan['protocol'],spec)
        self.assertEqual(list(groups),dev.PARTS)
        pilots = dev.pilot_points()
        seen = set(pilots)
        counts = Counter(map(trial.tangent,pilots))
        for stage,n in zip(dev.PARTS,[6,2,4],strict=True):
            cells = Counter()
            for row in groups[stage]:
                normal,along = trial.loads(row['jobs']['probe_0_0'])
                self.assertNotIn(normal,seen)
                seen.add(normal)
                cells[along] += 1
            self.assertEqual(cells,dict.fromkeys(trial.modes().values(),n))
            counts.update(cells)
        self.assertEqual(len(seen),100)
        rows = q.design(batch.read(q.SPEC),groups)
        self.assertEqual(Counter(len(x['jobs']) for x in rows),{4:200,8:100})
        seeds = []
        for row in rows:
            normal,along = trial.loads(row['jobs']['probe_0_0'])
            self.assertNotIn(normal,seen)
            seen.add(normal)
            counts[along] += 1
            seeds.extend(e['seed'] for e in row['jobs'].values())
        self.assertEqual(counts,dict.fromkeys(trial.modes().values(),50))
        self.assertEqual(len(seen),400)
        self.assertEqual(seeds,list(range(4214000,4215600)))

    def test_no_consumption_of_a_previously_used_group(self):
        bad = dict.fromkeys(trial.modes().values(),1)
        bad[next(iter(bad))] = 100
        with self.assertRaises((ValueError,RuntimeError)):
            dev.draw(batch.read(dev.SPEC),set(),bad)

    def test_stage_gates_reject_wrong_splits_models_and_denominators(self):
        # Public archived summaries only. No third-round exposure or independent truth required.
        for stage in dev.PARTS:
            d = batch.read(trial.study.HOME/(stage+'-summary.json'))
            self.assertTrue(batch.gate(d,stage,d['schedule']))
            self.assertFalse(batch.gate(dict(d,physical_coverage=False),stage,d['schedule']))
            self.assertFalse(batch.gate(dict(d,passed=False),stage,d['schedule']))
            for wrong in (dict(d,online=True),dict(d,schedule='other'),dict(d,stage='other'),
                          dict(d,minimum_mm=[.000999]*4),dict(d,group_bytes=[])):
                with self.assertRaises((ValueError,RuntimeError)):
                    batch.gate(wrong,stage,d['schedule'])
            broken = deepcopy(d)
            broken['counts']['PARTIAL'][0] -= 1
            with self.assertRaises((ValueError,RuntimeError)):
                batch.gate(broken,stage,d['schedule'])
        earlier = batch.read(trial.OLD)
        self.assertFalse(batch.gate(earlier,'qualification',earlier['schedule']))
        with self.assertRaises((ValueError,RuntimeError)):
            batch.gate(dict(earlier,passed=True,qualification=True,status='PASS'),
                       'qualification',earlier['schedule'])

    def test_receipts_are_never_replaced(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/'copy.json'
            pin = batch.sha(trial.SPEC)
            with self.assertRaises((ValueError,RuntimeError)):
                batch.copy_receipt(trial.SPEC,target,'wrong')
            self.assertFalse(target.exists())
            batch.copy_receipt(trial.SPEC,target,pin)
            self.assertEqual(batch.sha(target),pin)
            with self.assertRaises((ValueError,RuntimeError)):
                batch.copy_receipt(trial.SPEC,target,pin)

    def test_summary_must_be_bound_to_the_same_audit_and_lock(self):
        part = 'evaluation'
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            home = folder/'receipts'
            for d in (home,folder/'pred',folder/'audit'):
                d.mkdir()
            summary = batch.read(trial.study.HOME/(part+'-summary.json'))
            names = {f'family_{j:03d}':str(j) for j in range(32)}
            lock = folder/'pred/lock.json'
            scores = folder/'audit/audit.json'
            finish = folder/'finish.json'
            batch.pilot.put(finish,{'chain':'test'})
            batch.pilot.put(lock,dict(files=names))
            audit = {k:summary[k] for k in ('schedule','mechanical','physical_coverage','counts')}
            audit.update(files=names,part=part,lock=batch.sha(lock))
            batch.pilot.put(scores,audit)
            summary.update(scoring=batch.sha(scores),predictions=batch.sha(lock),acquisition=batch.sha(finish))
            batch.pilot.put(folder/'summary.json',summary)
            pin = summary['schedule']
            with self.assertRaises((ValueError,RuntimeError)):
                batch.freeze(folder,home,part,'wrong')
            self.assertEqual(list(home.iterdir()),[])
            digest,passed = batch.freeze(folder,home,part,pin)
            self.assertTrue(passed)
            self.assertEqual(digest,batch.sha(home/(part+'-summary.json')))
            lock.write_bytes(b'{}')
            with self.assertRaises((ValueError,RuntimeError)):
                batch.freeze(folder,folder,part,pin)
            self.assertFalse((folder/(part+'-summary.json')).exists())


if __name__=='__main__':
    unittest.main()
