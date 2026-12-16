"""Keep tracking, paired entry and exact physical return as separate requirements."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import run_phase4_station_roles as trial
import phase4_station_roles as audit
from phase4_station_roles import read,sha,SLOTS,ROLES
from test_phase4_hold_stations import history


class FixedRoles(unittest.TestCase):
    def setUp(self):
        self.cfg = read(trial.SPEC)
        stored = read(trial.light.PRIOR/'observer/physical.json')['stations']
        self.cal = {i:audit.sensor.validate_camera(stored[k]) for i,k in enumerate(('0','5','9'))}
        self.seed = self.cfg['seed_base']
        self.stops = {}
        for step,tag in zip(self.cfg['steps'],ROLES,strict=True):
            views = []
            for i,lenses in trial.order(tag):
                R,t = self.cal[i]
                meta = dict(cam_R=R.tolist(),cam_t=t.tolist(),pose=self.cfg['poses'][i],
                            index=i,entropy=[self.seed,i])
                meta.update({k:{} for k in lenses})
                views.append(meta)
            self.stops[tag] = dict(steps=step,stations=views,return_R=self.cal[0][0].tolist(),
                                   return_t=self.cal[0][1].tolist())

    def test_single_common_response_and_distinct_roles(self):
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(sha(trial.OLD/'summary.json'),self.cfg['prior'])
        s = read(trial.OLD/'summary.json')
        self.assertFalse(s['both'])
        self.assertEqual([(i,j,k) for i,k in s['hold'] for j,m in s['entry'] if m==k],[(5,9,6)])
        self.assertEqual(self.cfg['response'],trial.light.SETTINGS[6])
        for tag,stop in self.stops.items():
            self.assertEqual(trial.order(tag),((1,('wide',)),(2,('wide','narrow')))
                             if tag=='arrival' else ((1,('wide',)),))
            self.assertEqual(audit.assign(trial,tag,stop,self.cfg,self.seed),stop['stations'])
        for defect in ('swap','missing','repeat','noise','extra','pose','step'):
            item = deepcopy(self.stops['arrival'])
            views = item['stations']
            if defect=='swap':
                views.reverse()
            elif defect=='missing':
                views[1].pop('narrow')
            elif defect=='repeat':
                views.append(views[1])
            elif defect=='noise':
                views[1]['entropy'] = views[0]['entropy']
            elif defect=='extra':
                views[0]['narrow'] = {}
            elif defect=='pose':
                views[1]['pose'] = views[0]['pose']
            else:
                item['steps'] += 1
            with self.assertRaises(ValueError):
                audit.assign(trial,'arrival',item,self.cfg,self.seed)

    def test_measured_assignment_and_return(self):
        def valid(stops):
            return audit.check_poses(stops,self.cfg,self.cal[0],self.cal)['stable']
        self.assertTrue(valid(self.stops))
        for defect in ('return','hold','entry','switch'):
            stops = deepcopy(self.stops)
            if defect=='return':
                stops['park']['return_t'][1] += 1.01e-8
            elif defect=='hold':
                stops['verify']['stations'][0]['cam_t'][2] -= 1.01e-8
            elif defect=='entry':
                stops['arrival']['stations'][1]['cam_t'][0] += 1.01e-8
            else:
                stops['arrival']['stations'][0]['cam_R'] = stops['arrival']['stations'][1]['cam_R']
            self.assertFalse(valid(stops))

    def test_only_complete_and_timely_records_receive_optical_credit(self):
        proof = dict(passed=True,records={n:dict(passed=True,support=dict(steps=207)) for n in SLOTS})
        runs = {n:history() for n in SLOTS}
        def eligible():
            return audit.summarize(self.cfg,runs,proof)['passed']
        self.assertFalse(eligible())
        for rec in runs.values():
            rec['entry'].update(total_ms=200.,combined=True)
        self.assertTrue(eligible())
        proof['records'][SLOTS[0]]['support']['steps'] -= 1
        self.assertFalse(eligible())
        proof['records'][SLOTS[0]]['support']['steps'] += 1
        rec = runs[SLOTS[2]]
        rec['control_ms'] = 200.01
        self.assertFalse(eligible())
        rec['control_ms'] = 200.
        rec['rows']['verify']['action'] = 'missing'
        rec.update(audit.series(rec['rows']))
        self.assertFalse(eligible())
        self.assertEqual(rec['first_break'],'verify')
        self.assertNotIn('park',rec['continuing'])
        rec['continuing'].append('park')
        with self.assertRaises(ValueError):
            eligible()


class FixedRoleArchive(unittest.TestCase):
    def test_motion_prediction_and_first_shot_outcome(self):
        root = trial.HOME/trial.ID
        audit_dir = root/'observer'
        batch = read(root/'registration.json')
        files = read(root/'lock.json')
        launch,lock,proof,scores,summary = [read(audit_dir/(s+'.json')) for s in
                                           ('start','lock','physical','scores','summary')]
        self.assertEqual(launch['plan'],read(trial.SPEC))
        self.assertEqual(launch['plan'],batch['sweep'])
        self.assertEqual(batch['closed_commands'],read(trial.light.PRIOR/'registration.json')['closed_commands'])
        self.assertEqual(files['registration.json'],sha(root/'registration.json'))
        self.assertEqual(launch['registration'],files['registration.json'])
        self.assertEqual(launch['lock'],sha(root/'lock.json'))
        self.assertEqual(launch['sources'],batch['acquisition_sources'])
        self.assertEqual(lock['start'],sha(audit_dir/'start.json'))
        self.assertEqual(list(lock['files']),[n+'.json' for n in SLOTS])
        for k,v in launch['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for key,stem in (('scores','scores'),('lock','lock'),('mechanics','physical')):
            self.assertEqual(summary[key],sha(audit_dir/(stem+'.json')))
        for k,v in audit.summarize(launch['plan'],scores,proof).items():
            self.assertEqual(summary[k],v,k)
        for name,rec in proof['records'].items():
            if rec['passed']:
                self.assertTrue(all(r['exact'] for r in rec['exact'].values()))
                self.assertTrue(all(rec['matching'].values()) and rec['camera']['stable'])
                self.assertTrue(rec['anchored'] and rec['intact'] and rec['healthy'])
                self.assertEqual(rec['support']['steps'],207)
                expected = {f'{name}/sweep/{i:02}_{tag}_{role}.npz' for tag in ROLES
                            for i,roles in trial.order(tag) for role in roles}
                self.assertEqual({k for k in files if k.startswith(name+'/sweep/')},expected)
            row = scores[name]['entry']
            if row is not None:
                self.assertEqual(row['combined'],row['total_ms']<=200.)
                self.assertEqual(row['passed'],all(row[k] for k in
                                                    ('wide_ok','narrow_ok','wide_time','narrow_time')))
        if proof['passed']:
            for k,n in (('wide',36),('narrow',4),('storage',40)):
                self.assertEqual(proof['times'][k]['count'],n)
        self.assertFalse(any(summary[k] for k in ('online','authority','qualification','new_families',
                                                  'closures','staging_authority')))


if __name__=='__main__':
    unittest.main()
