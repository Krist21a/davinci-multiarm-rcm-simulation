"""Select the wall fit by image state alone. Missing fits cannot authorize a command."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import run_phase4_role_wall as live
from run_phase4_role_wall import read,sha,review


class Routing(unittest.TestCase):
    def setUp(self):
        base = dict(observed=True,state='near',jaw='closed',front_m=[0,0,.13])
        revised = dict(base,front_m=[0,0,.1301])
        self.data = dict(bound=True,digest='c'*64,control=base,estimate=revised,quality={'samples':200})

    def test_both_depth_estimates_come_from_the_current_frame(self):
        item = live.route(self.data)
        self.assertEqual(item['front_m'],self.data['estimate']['front_m'])
        self.assertEqual(item['wall_control'],self.data['control'])
        self.assertEqual(item['wall_quality'],self.data['quality'])
        self.assertEqual(item['digest'],self.data['digest'])
        self.assertNotIn('bound',self.data['estimate'])

    def test_near_refuses_incomplete_readings(self):
        for patch in [{'quality':None},{'estimate':None},{'estimate':dict(self.data['estimate'],jaw='open')},
                      {'estimate':dict(self.data['estimate'],state='remote')},
                      {'control':dict(self.data['control'],observed=False)}]:
            self.assertFalse(live.route(dict(self.data,**patch))['bound'])
        other = dict(self.data['estimate'],digest='c'*64)
        with self.assertRaises(ValueError):
            live.route(dict(self.data,estimate=other))

    def test_preserve_remote_and_reject_late(self):
        row = dict(self.data['control'],state='remote')
        update = dict(self.data,control=row,estimate=None,quality=None)
        self.assertEqual(live.route(update),dict(row,digest='c'*64,bound=True))
        with self.assertRaises(ValueError):
            live.route(dict(self.data,control=row))
        backend = Mock()
        backend.read.return_value = dict(result=self.data,late=True)
        self.assertTrue(live.Reader(backend).read(None)['late'])
        backend.read.assert_called_once_with(None)


class Composition(unittest.TestCase):
    def setUp(self):
        self.root = live.HOME/live.ID
        self.plan = read(live.SPEC)
        self.reg = read(self.root/'registration.json')
        self.work = read(self.root/'audit/summary.json')
        self.optics = read(self.root/'observer/summary.json')
        self.guards = read(self.root/'observer/guard_summary.json')

    def test_fit_and_sync_proofs(self):
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(self.plan,self.reg['sweep'])
        self.assertEqual(self.plan['wall'],sha(live.PAIR/'summary.json'))
        self.assertEqual(self.plan['sync'],sha(live.HISTORY/'observer/guard_summary.json'))
        for k,v in self.reg['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in read(live.previous.SPEC).items():
            if k not in ('id','seed_base'):
                self.assertEqual(self.plan[k],v,k)

    def test_bindings_and_history(self):
        root = self.root
        files = read(root/'lock.json')
        start = read(root/'observer/start.json')
        seal = read(root/'observer/lock.json')
        self.assertEqual(start['sources'],self.reg['acquisition_sources'])
        self.assertEqual(start['plan'],self.plan)
        self.assertEqual(files['registration.json'],sha(root/'registration.json'))
        self.assertEqual(start['registration'],files['registration.json'])
        self.assertEqual(start['lock'],sha(root/'lock.json'))
        self.assertEqual(self.work['start'],start['registration'])
        self.assertEqual(self.work['lock'],start['lock'])
        self.assertEqual(self.work['scores'],sha(root/'audit/scores.json'))
        self.assertEqual(self.optics['motion'],sha(root/'audit/summary.json'))
        self.assertEqual(self.optics['scores'],sha(root/'observer/scores.json'))
        self.assertEqual(self.optics['lock'],sha(root/'observer/lock.json'))
        self.assertEqual(seal['start'],sha(root/'observer/start.json'))
        self.assertEqual(list(seal['files']),[n+'.json' for n in live.SLOTS])
        self.assertEqual(self.guards['guards'],sha(root/'observer/guards.json'))
        self.assertEqual(self.guards['observation'],sha(root/'observer/summary.json'))
        self.assertFalse(self.guards['authority'] or self.guards['qualification'])

    def test_score_all_three_observers_without_granting_authority(self):
        moves = read(self.root/'audit/scores.json')
        scores = read(self.root/'observer/scores.json')
        checks = read(self.root/'observer/guards.json')
        for k,v in live.audit.work.summarize(moves).items():
            self.assertEqual(self.work[k],v)
        prior = read(live.REPLAY/'physical.json')['times']['narrow']['median_ms']
        for k,v in live.audit.summarize(self.plan,scores,self.work,prior).items():
            self.assertEqual(self.optics[k],v)
        for k,v in review.summarize(checks).items():
            self.assertEqual(self.guards[k],v)
        for name,exercise in moves.items():
            observations = exercise['observations']
            self.assertEqual(list(observations),list(checks[name]))
            for key,obs in observations.items():
                self.assertEqual(obs['ms'],checks[name][key]['elapsed_ms'])
                if obs['accepted']:
                    self.assertTrue(obs['replay'] and obs['ms']<=200.)
                if key in ('adjusted','settled') and obs['accepted']:
                    self.assertIn('prediction',obs)
        self.assertEqual(self.guards['pairs'],self.work['shots'])
        self.assertEqual(self.guards['passed'],self.optics['passed'] and self.guards['comparison_complete'])
        self.assertFalse(self.work['closures'] or self.work['advance_authority'] or self.work['cut_authority']
                         or self.optics['authority'] or self.optics['qualification'])


if __name__=='__main__':
    unittest.main()
