from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_terminal_bank_scale as study
from phase4_terminal_bank_scale import read,sha,bank


class TerminalBankScale(unittest.TestCase):
    def test_terminal_measurements_cannot_enter_fit(self):
        data = read(study.CALIBRATION)['samples']
        with self.assertRaisesRegex(ValueError,'wrong calibration length'):
            study.sample(data,read(study.CAL)['gradient'])
        g = study.sample([r[:4] for r in data],read(study.CAL)['gradient'])
        for m,cal in study.calibrate().items():
            self.assertEqual(cal['fit'],study.fit(g,m))
            self.assertEqual(cal['folds'],[study.fit(g[:i]+g[i+1:],m) for i in range(4)])
            if m!='affine':
                self.assertEqual(cal['fit'][1],0.)

    def test_two_banks_and_visible_background(self):
        b = dict(lip_px=8.,rim_px=12.,wall=8,face=12,background=6,margin_mm=30.)
        h = bank.extent([b,b],.003)
        self.assertEqual(h.shape,(2,))
        for x in [dict(b,lip_px=5.),dict(b,margin_mm=2.),dict(b,wall=4),dict(b,background=5)]:
            with self.assertRaises(ValueError):
                bank.extent([x,b],.003)
        with self.assertRaises(ValueError):
            bank.length(np.array([1.]),(0.,9.))

    def test_tampering_and_denominator(self):
        rows = read(study.HOME/study.ID/'scores.json')
        bad = deepcopy(rows)
        next(iter(bad.values()))['values']['local']['mm'] = 9.
        with self.assertRaisesRegex(ValueError,'wrong estimate'):
            study.summarize(bad)
        rows.popitem()
        with self.assertRaisesRegex(ValueError,'missing shutter'):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'fc9953655331354b3357382e97cbfd91ab07128704eb45888d5370132f9cdbc5')
        self.assertEqual(sha(root/'lock.json'),'a529e3ee3c8a5a13773c98d24a3c8a32dba56d28fd47dbd4fa606b3c3143c1bc')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['full'],report['partial'],report['resumed']),(34,4,28))
        self.assertEqual(report['eligible'],['span','local'])
        self.assertEqual(report['native']['overlap'],26)
        for m in report['eligible']:
            s = report['methods'][m]
            self.assertEqual((s['covered'],s['overlap'],s['gained'],s['high']),(34,28,2,0))
            self.assertTrue(all(x['worst_mm']<.06 and max(x['partial'])<8.5 for x in s['folds']))
