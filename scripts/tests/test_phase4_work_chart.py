"""No extrapolation between optical ranges. No borrowing future review frames."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
import phase4_work_chart_v3 as chart


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class WorkLandmark(unittest.TestCase):
    def test_range_from_optical_positions_only(self):
        x = dict(observed=True,u=[1.,0.,0.],v=[0.,1.,0.],remaining_mm=6.92,front_m=[0.,0.,.13],
                 tip_m=[0.,-.001,.13],correction_m=[0.,0.,0.])
        self.assertEqual(chart.coordinates(x)[0],'near')
        x['tip_m'][1]=-.005
        self.assertEqual(chart.coordinates(x)[0],'remote')
        x['tip_m'][1]=-.003
        self.assertIsNone(chart.coordinates(x)[0])
        self.assertIsNone(chart.coordinates(dict(x,u=x['v']))[0])
        self.assertEqual(chart.landmark(x)['prefix'],5)
        self.assertIsNone(chart.landmark(dict(x,remaining_mm=3.46)))
        self.assertIsNone(chart.landmark(x,dict(verdict='PARTIAL',prefix=5)))
        self.assertIsNone(chart.landmark(x,dict(verdict='FULL',prefix=7)))

    def test_all_three_versions_preserve_failures(self):
        previous = None
        for version,passed in ((1,0),(2,7),(3,8)):
            d = ROOT/f'validation/task/phase4_work_chart_v{version}'
            lock = load(d/'lock.json')
            report = load(d/'summary.json')
            self.assertEqual(digest(d/'lock.json'),report['lock'])
            for k,v in lock.items():
                self.assertEqual(digest(d/k),v)
            spec = load(d/'registration.json')
            for k,v in spec['sources'].items():
                self.assertEqual(digest(ROOT/k),v,k)
            output = load(d/'predictions.json')
            self.assertEqual(sum(r['passed'] for r in report['slots'].values()),passed)
            self.assertFalse(report['new_families'] or report['online'] or report['qualified'])
            current = {}
            for name,frames in output.items():
                self.assertEqual(list(frames),spec['shutters'])
                for j,(key,frame) in enumerate(frames.items()):
                    current[name,key] = frame['sha256']
                    self.assertEqual(frame['review'],f'{j:03d}_review' if j%2 else None)
                    if version==3:
                        self.assertEqual(frame['estimate']['cross_checked'],bool(j%2))
                        self.assertLessEqual(frame['ms'],200.)
            self.assertEqual(len(current),64)
            if previous is not None:
                self.assertEqual(previous,current)
            previous = current
        self.assertEqual(set(spec['calibration']['inputs']),{'fit_0','fit_1'})
        for slot in report['slots'].values():
            self.assertTrue(all(c['correct'] and max(c['axis_deg'])<=3. for c in slot['calls']))
            for m in slot['summary'].values():
                self.assertLessEqual(m['max'],.4)
                self.assertLessEqual(m['p95'],.25)


if __name__=='__main__':
    unittest.main()
