"""An overlapping pair of passive WORK exposures has no unmeasured transition step."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_sag_refresh as r
from phase4_sag_refresh import read, sha, trial


def row(error):
    return dict(compatible=True, ok=True, stage=dict(error_mm=error))


class Renewal(unittest.TestCase):
    def test_changeover_must_cover_both_estimates_and_all_steps(self):
        a = np.zeros(3)
        b = np.array([.04,0.,0.])
        path = np.linspace(a,2*b,16)
        good = r.window(path,a,b)
        self.assertEqual(r.audit(good,row(0.),row(abs(path[8,0]-.04))), (False,True))
        self.assertEqual(len(good['fixed_mm']),16)
        self.assertEqual(len(good['updated_mm']),8)
        self.assertEqual(good['change_mm'],.04)
        for tick in range(16):
            p = path.copy()
            p[tick] = [-.05,0.,0.]
            self.assertFalse(r.window(p,a,b)['passed'])
        for value in (-.02,.06):
            p = path.copy()
            p[8,0] = value
            self.assertFalse(r.window(p,a,b)['passed'])
        step = np.array([.05,0.,0.])
        fixed = r.window(np.tile(.5*step,(16,1)),a,step)
        self.assertLess(fixed['worst_mm'],.05)
        self.assertFalse(fixed['passed'])

    def test_no_replacement_or_shortening(self):
        a = np.zeros(3)
        p = np.zeros((16,3))
        self.assertFalse(r.window(p,None,a)['passed'])
        missing = r.window(p,a,None)
        self.assertEqual(r.audit(missing,row(0.),dict(compatible=False)), (True,False))
        missing['passed'] = True
        with self.assertRaises(ValueError):
            r.audit(missing,row(0.),dict(compatible=False))
        with self.assertRaises(ValueError):
            r.window(p[:15],a,a)
        p[8,0] = np.nan
        with self.assertRaises(ValueError):
            r.window(p,a,a)

    def test_layout_preserves_previous_study(self):
        saved = r.hold.OUT
        with r.layout():
            self.assertEqual(r.hold.OUT, r.OUT)
            self.assertEqual(trial.base.plan()['hold_ticks'],[30,38,46])
            self.assertEqual(trial.base.plan()['follow_ticks'],7)
            self.assertEqual(trial.base.plan()['n'], len(r.SLOTS))
        self.assertEqual(saved, r.hold.OUT)
        self.assertEqual(trial.base.plan()['hold_ticks'], [8,23,38])


class FreshEvidence(unittest.TestCase):
    def setUp(self):
        self.home = trial.HOME
        self.result = read(self.home/'estimates/summary.json')
        self.data = read(self.home/'estimates/scores.json')

    def test_fresh_capture_and_pinned_measurements(self):
        summary = self.result
        self.assertEqual(sha(self.home/'estimates/summary.json'),'53ddf2dcb48ce23a4bfa07c8c58d9addacb2e1b3704ff8167959abf50431f2a8')
        self.assertEqual(sha(self.home/'estimates/scores.json'),summary['scores'])
        self.assertEqual(sha(self.home/'finish.json'),summary['capture'])
        finish = read(self.home/'finish.json')
        start = read(self.home/'start.json')
        self.assertEqual(sha(self.home/'start.json'),finish['start'])
        self.assertEqual(start['protocol'],read(trial.SPEC))
        self.assertEqual(start['preloads'],read(trial.PREVIOUS/'start.json')['preloads'])
        self.assertEqual(list(finish['slots']),r.SLOTS)
        for path,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for k,v in finish['slots'].items():
            self.assertEqual(v['preload'],start['preloads'][k])
            self.assertEqual(v['uncut'],v['final'])
        for label,key in [('optical','optical'),('estimates','lock')]:
            base = self.home/label
            lock = read(base/'lock.json')
            self.assertEqual(sha(base/'lock.json'),summary[key])
            self.assertEqual(sha(base/'start.json'),lock['start'])
            self.assertEqual(list(lock['files']),r.SLOTS)
        light = read(self.home/'optical/start.json')
        self.assertEqual(light['code'],sha(Path(r.hold.__file__)))
        self.assertEqual(light['observer'],sha(Path(r.hold.sensor.__file__)))
        self.assertEqual(light['capture'],summary['capture'])
        self.assertEqual(light['plan'],trial.PIN)
        self.assertEqual(light['calibration'],sha(r.check.CAL))
        self.assertEqual(read(self.home/'estimates/start.json'),dict(optical=summary['optical']))
        prior = read(trial.PREVIOUS/'estimates/scores.json')
        photos = lambda data:{row['sha256'] for s in data.values() for row in s['rows']}
        self.assertEqual(len(photos(self.data) | photos(prior)),36)
        self.assertFalse(summary['new_families'] or summary['online'] or summary['qualification']
                         or summary['closure_authority'] or summary['proposed_stage_executed'])

    def test_reproduce_errors_denominators_and_support(self):
        report = r.summarize(self.data)
        self.assertTrue(all(self.result[k] == v for k,v in report.items()))
        for sample in self.data.values():
            support = sample['support']
            self.assertEqual((support['steps'],support['motion_steps'],support['hold_steps']),(477,160,159))
            self.assertLessEqual(support['peak_delta_mm'],.020)
            self.assertLessEqual(max(support['hold_delta_mm']),.020)
            for arm in r.hold.ARMS:
                self.assertGreaterEqual(support[arm]['retained'],3)
                self.assertGreaterEqual(support[arm]['min_deep_nodes'],2)
                self.assertGreaterEqual(support[arm]['deepest_mm'],2.5)
            for row in sample['rows']:
                if not row['compatible']:
                    self.assertFalse(row['ok'])
                    continue
                good = row['original_compatible'] and row['angle']['ok'] and row['angle']['solver_ok']
                good &= row['angle']['state']=='compatible' and row['blade_ms']<=200.
                good &= row['raw']['correct'] and row['raw']['tip_mm']<.05
                good &= row['assisted']['correct'] and max(row['assisted'][k+'_mm']
                                                          for k in ('tip','target','vector'))<.05
                good &= row['stage']['ok'] and row['stage']['error_mm']<.05
                self.assertEqual(bool(good),row['ok'])
        self.assertTrue(report['passed'])
        self.assertEqual((report['spatial'], report['incorrect']),(18,0))
        for key,expected in [('30',(6,6,4,6,2,0)),('38',(6,6,2,6,4,0))]:
            group = report['windows'][key]
            self.assertEqual(tuple(group[k] for k in ('n','valid','fixed','held','gained','lost')),expected)
            self.assertLess(max(group['max_mm'],group['change_mm']),.05)
            self.assertGreaterEqual(group['fixed_max_mm'],.05)

    def test_missing_boundary_mixed_images_and_inadequate_sag(self):
        for reason in ('pair','step','repeat','support'):
            data = deepcopy(self.data)
            slot = data[r.SLOTS[0]]
            if reason == 'pair':
                slot['comparisons'].pop()
            elif reason == 'step':
                slot['rows'][1]['step'] -= 1
            elif reason == 'repeat':
                slot['rows'][1]['sha256'] = slot['rows'][0]['sha256']
            else:
                slot['agreement']['node_mm'] = .00002
            with self.assertRaises(ValueError):
                r.summarize(data)
        self.data[r.SLOTS[0]]['rows'][4]['material']['target_mm'] = .499
        self.assertEqual(r.summarize(self.data)['status'],'INSUFFICIENT_SAG')


if __name__ == '__main__':
    unittest.main()
