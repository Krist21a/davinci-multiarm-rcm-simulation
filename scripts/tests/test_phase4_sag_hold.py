"""A hold requires the whole motion and follow-up window, including intermediate instants."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_sag_hold as hold
from phase4_sag_hold import trial,read,sha


def fixture():
    commands,stops,holds,trace = [],[],[],[]
    tcp = np.zeros((477,2,3,4))
    def tick(phase,down):
        i = len(trace)
        trace.append(dict(phase=phase,time_s=4.+.05*i))
        tcp[i,:,2,3] = -down*.000001
        return i
    for _ in range(143):
        tick('preload',0)
    for index,value in enumerate([0,1000,0]):
        begin = len(trace)
        holds.append(dict(begin=begin,end=begin+52,index=index,down_um=value))
        for t in range(1,54):
            j = len(stops)
            i = tick('entry_level_'+str(j) if t<=38 else 'follow_'+str(index),value)
            if t in (8,23,38):
                stops.append(dict(step=i,index=index,down_um=value,key=hold.KEYS[j],tick=t))
        if index<2:
            for down in trial.sweep(value,1000-value):
                i = tick('sweep_'+str(index+1),down)
                commands.append(dict(step=i,down_um=down,q={a:[0.]*6 for a in hold.ARMS}))
    for _ in range(15):
        tick('ready',0)
    return dict(holds=holds,commands=commands,stops=stops),trace,tcp


def scenario():
    data = {}
    for slot in hold.SLOTS:
        rows = []
        for i,key in enumerate(hold.KEYS):
            level = [0,1000,0][i//3]
            timing = dict(passed=True,errors_mm=[.01]*16,worst_mm=.01,max_move_mm=.01)
            rows.append(dict(slot=slot,index=i//3,tick=[8,23,38][i%3],key=key,sha256=slot+key,command_um=level,
                             compatible=True,ok=True,angle=dict(ms=50.),blade_ms=80.,timing=timing,
                             stage=dict(error_mm=.01),material=dict(target_mm=.1+.0006*level)))
        data[slot] = dict(rows=rows)
    return data


class PlateauChecks(unittest.TestCase):
    def test_timing_and_actually_applied_displacement_at_every_step(self):
        log,track,tcp = fixture()
        result = hold.trajectory(log,track,tcp,np.eye(3))
        self.assertEqual((result['motion_steps'],result['hold_steps']),(160,159))
        self.assertLess(result['peak_delta_mm'],1.e-8)
        for i in (143,196,224,276,328,333,409,460):
            bad = tcp.copy()
            bad[i,1,1,3] += .000021
            with self.assertRaises(ValueError):
                hold.trajectory(log,track,bad,np.eye(3))
        for section,field in [('commands','down_um'),('holds','end'),('stops','tick')]:
            bad = deepcopy(log)
            bad[section][-1][field] += 1
            with self.assertRaises(ValueError):
                hold.trajectory(bad,track,tcp,np.eye(3))
        track[309]['time_s'] += .01
        with self.assertRaises(ValueError):
            hold.trajectory(log,track,tcp,np.eye(3))

    def test_predeclared_delay_does_not_hide_early_failure(self):
        data = scenario()
        row = data['view_5']['rows'][0]
        row['timing']['errors_mm'][9] = .05
        row['timing'].update(passed=False,worst_mm=.05)
        report = hold.summarize(data)
        self.assertTrue(report['passed'])
        self.assertEqual([v['held'] for v in report['windows'].values()],[5,6,6])
        data['view_7']['rows'][5]['timing'] = row['timing']
        report = hold.summarize(data)
        self.assertEqual(report['status'],'FAIL')
        self.assertEqual(report['spatial'],18)
        row['timing']['passed'] = True
        with self.assertRaises(ValueError):
            hold.summarize(data)

    def test_unknowns_missing_coverage_and_incomplete_exposures(self):
        data = scenario()
        rows = data['view_5']['rows']
        rows[0].update(compatible=False,ok=False,timing=dict(passed=False,max_move_mm=.07))
        result = hold.summarize(data)
        self.assertFalse(result['passed'])
        self.assertEqual(result['windows']['8']['unknown'],1)
        rows[5]['material']['target_mm'] = .499
        self.assertEqual(hold.summarize(data)['status'],'INSUFFICIENT_SAG')
        rows.pop()
        with self.assertRaises(ValueError):
            hold.summarize(data)


class HeldEvidence(unittest.TestCase):
    def setUp(self):
        self.root = trial.HOME
        self.s = read(self.root/'estimates/summary.json')
        self.data = read(self.root/'estimates/scores.json')

    def test_sealed_programs_photos_and_projections(self):
        self.assertEqual(sha(self.root/'estimates/summary.json'),'21056dd80f670b8cb9c9acef8ae17e5b041e656a70dfa3d190e79a5b24c537d2')
        s = self.s
        self.assertEqual(sha(self.root/'estimates/scores.json'),s['scores'])
        self.assertEqual(sha(self.root/'finish.json'),s['capture'])
        finish = read(self.root/'finish.json')
        self.assertEqual(sha(self.root/'start.json'),finish['start'])
        start = read(self.root/'start.json')
        self.assertEqual(start['protocol'],trial.plan())
        self.assertEqual(list(finish['slots']),trial.SLOTS)
        self.assertEqual(len(set(start['preloads'].values())),2)
        for path,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for slot,record in finish['slots'].items():
            self.assertEqual(start['preloads'][slot],record['preload'])
            self.assertEqual(record['uncut'],record['final'])
        for name,key in [('optical','optical'),('estimates','lock')]:
            path = self.root/name
            self.assertEqual(sha(path/'lock.json'),s[key])
            lock = read(path/'lock.json')
            self.assertEqual(sha(path/'start.json'),lock['start'])
            self.assertEqual(list(lock['files']),trial.SLOTS)
        light = read(self.root/'optical/start.json')
        self.assertEqual(light['code'],sha(Path(hold.__file__)))
        self.assertEqual(light['observer'],sha(Path(hold.sensor.__file__)))
        self.assertEqual(light['calibration'],sha(hold.check.CAL))
        self.assertEqual(light['plan'],trial.PIN)
        self.assertEqual(light['capture'],s['capture'])
        self.assertEqual(read(self.root/'estimates/start.json'),dict(optical=s['optical']))
        self.assertFalse(s['online'] or s['closure_authority'] or s['proposed_stage_executed']
                         or s['new_families'] or s['qualification'])

    def test_recompute_the_full_time_windows_and_all_denominators(self):
        result = hold.summarize(self.data)
        self.assertTrue(all(self.s[k]==v for k,v in result.items()))
        for slot,record in self.data.items():
            support = record['support']
            self.assertEqual((support['motion_steps'],support['hold_steps']),(160,159))
            self.assertLessEqual(support['peak_delta_mm'],.020)
            self.assertLessEqual(max(support['hold_delta_mm']),.020)
            for arm in hold.ARMS:
                self.assertGreaterEqual(support[arm]['retained'],3)
                self.assertGreaterEqual(support[arm]['min_deep_nodes'],2)
                self.assertGreaterEqual(support[arm]['deepest_mm'],2.5)
            for row in record['rows']:
                self.assertEqual(row['slot'],slot)
                time = row['timing']
                travel = np.linalg.norm(time['local_mm'],axis=1)
                np.testing.assert_allclose(travel,time['movement_mm'],rtol=0.,atol=1.e-8)
                self.assertEqual(len(travel),16)
                self.assertAlmostEqual(max(travel),time['max_move_mm'])
                if row['compatible']:
                    self.assertTrue(row['original_compatible'])
                    self.assertAlmostEqual(time['initial_mm'],row['stage']['error_mm'],places=9)
                    self.assertEqual(len(time['errors_mm']),16)
                    first = next((i for i,e in enumerate(time['errors_mm']) if e>=.05),None)
                    self.assertEqual(first,time['first_violation_tick'])
                    self.assertEqual(time['passed'],first is None)
                    good = row['angle']['ok'] and row['angle']['solver_ok'] and row['stage']['ok']
                    good &= row['angle']['state']=='compatible' and row['blade_ms']<=200.
                    good &= row['raw']['correct'] and row['raw']['tip_mm']<.05
                    good &= row['assisted']['correct'] and max(row['assisted'][k+'_mm']
                                                             for k in ('tip','target','vector'))<.05
                    self.assertEqual(bool(good),row['ok'])
                else:
                    self.assertFalse(row['ok'] or time['passed'])
                    self.assertNotIn('errors_mm',time)
        self.assertEqual([v['held'] for v in result['windows'].values()],[2,4,4])
        self.assertEqual((result['spatial'],result['incorrect'],result['status']),(18,0,'FAIL'))
        self.assertTrue(all(result['coverage'].values()))
        self.assertFalse(result['passed'])


if __name__=='__main__':
    unittest.main()
