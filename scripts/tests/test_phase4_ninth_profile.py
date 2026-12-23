"""The two optical profiles share training groups but no contour bytes or coordinates."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_ninth_profile as fit
from phase4_ninth_profile import HOME,ROOT,base,contour,read,sha

P = HOME/fit.ID
PIN = 'ce31fc72c9c04fb2ecba8f2d7e5b6258e819675886a0ee00a0c99bd8d5054fd5'


class NinthProfileTests(unittest.TestCase):
    def test_only_original_training_inputs(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(cfg['source'],sha(HOME/base.ID/'summary.json'))
        self.assertEqual(cfg['train'],read(HOME/base.ID/'start.json')['train'])
        self.assertEqual(cfg['columns'],[9])
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        result = base.summarize(read(P/'scores.json'))
        self.assertEqual(read(P/'summary.json'),dict(result,start=sha(P/'start.json'),
            scores=sha(P/'scores.json'),profile=sha(P/'profile.json')))
        self.assertEqual(result['used'],[[1920]]*4)
        self.assertFalse(result['authority'] or result['qualification'])

    def test_no_blank_template_detections(self):
        blob = (P/'profile.json').read_bytes()
        old = sha(HOME/base.ID/'profile.json')
        with self.assertRaises(ValueError):
            contour.load_profile(blob,old)
        values = contour.load_profile(blob,sha(P/'profile.json'))
        self.assertTrue((np.ptp(values,axis=(1,2))>0).all())
        m = contour.Localizer(values)
        self.assertEqual(m.locate(np.zeros((*contour.SIZE,3),np.uint8)),[None]*4)
