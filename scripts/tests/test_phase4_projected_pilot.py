"""Lock the new pilot, verify mixed loading and retain the earlier failures."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_projected_pilot as trial
import phase4_projected_audit as dispatch


class ProjectedPilot(unittest.TestCase):
    def test_pinned_acquisition(self):
        self.assertEqual(trial.sha(trial.PLAN),'e45865b00625bc3f001a4487d039c042954f7d5fb394e0395d2090e583586c66')
        plan = trial.read(trial.PLAN)
        self.assertEqual(plan['protocol'],trial.read(trial.SPEC))
        self.assertTrue(all(trial.sha(ROOT/n)==v for n,v in plan['sources'].items()))
        self.assertEqual(trial.sha(trial.OLD),plan['protocol']['failure'])
        for f in (trial.OLD,trial.pilot.FAILED):
            failed = trial.read(f)
            self.assertEqual(failed['status'],'FAIL')
            self.assertFalse(failed['qualification'] or failed['online'])
        points = trial.validate(plan['groups']['pilot'],4210000,32)
        self.assertEqual(points,set(map(tuple,plan['protocol']['corners_um'])))
        for j in (0,1):
            self.assertEqual({trial.tangent(p)[j] for p in points},{-12,-6,6,12})

    def test_no_repeated_family_or_offset(self):
        rows = trial.read(trial.PLAN)['groups']['pilot']
        bad = deepcopy(rows)
        for name,e in bad[1]['jobs'].items():
            e.update({k:rows[0]['jobs'][name][k] for k in ('actual_um','along_um')})
        with self.assertRaises((ValueError,RuntimeError)):
            trial.validate(bad,4210000,32)
        bad = deepcopy(rows)
        bad[0]['jobs']['probe_0_1']['offset_mm'] = bad[0]['jobs']['probe_0_0']['offset_mm']
        with self.assertRaises((ValueError,RuntimeError)):
            trial.validate(bad,4210000,32)

    def test_motion_measured_not_inferred_from_the_schedule(self):
        u,v = np.eye(3)[:2]
        signs = trial.pilot.audit.audit.score.cut.SIDES
        for row in trial.read(trial.PLAN)['groups']['pilot']:
            job = row['jobs']['probe_0_0']
            tcp = np.zeros((672,2,3,4))
            for j,arm in enumerate(trial.ARMS):
                normal = job['actual_um'][arm]
                along = job['along_um'][arm]
                motion = np.array([-signs[arm]*(normal-50),along,0.])*1.e-6
                tcp[1:8:2,j,:,3] = np.outer(np.arange(4)/3.,motion)
                tcp[7:,j,:,3] = motion
                for k,mm in enumerate((.05,.10,.15,.20)):
                    self.assertAlmostEqual(trial.along_step(mm,along),k*motion[1]/3.)
            checks = trial.measured(tcp,u,v,job)
            self.assertTrue(all(s['passed'] for s in checks.values()))
            plan = trial.read(trial.PLAN)
            args = SimpleNamespace(action='audit',pin=trial.sha(trial.PLAN))
            def score(a,reg):
                self.assertIs(trial.pilot.measured,dispatch.measured)
                for k in range(2):
                    self.assertEqual(trial.pilot.measured(tcp,u,v,job),checks)
                    self.assertIs(trial.pilot.measured,dispatch.measured)
            dispatch.execute(args,plan,trial.PLAN,'pilot',None,[],score)
            self.assertIs(trial.pilot.measured,dispatch.BASE_MEASURE)
            self.assertIs(trial.measured,dispatch.MIXED_MEASURE)
            displaced = tcp.copy()
            displaced[5,0,2,3] += 2.1e-6
            self.assertFalse(trial.measured(displaced,u,v,job)['psm1']['passed'])
            drift = tcp.copy()
            drift[-1,1,1,3] -= 2.1e-6
            self.assertFalse(trial.measured(drift,u,v,job)['psm3']['passed'])
            wrong = deepcopy(job)
            wrong['along_um']['psm3'] *= -1
            with self.assertRaises((ValueError,RuntimeError)):
                trial.measured(tcp,u,v,wrong)


if __name__=='__main__':
    unittest.main()
