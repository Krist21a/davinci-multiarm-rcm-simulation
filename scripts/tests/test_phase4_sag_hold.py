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


if __name__=='__main__':
    unittest.main()
