"""The post-lock error decomposition may neither select new rows nor count duplicates as new stops."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','tests','analysis','vision','learn')]
import phase4_exchange_error as diag
from phase4_exchange_error import HOME,sha,read


class ExchangeError(unittest.TestCase):
    def test_ray_only_on_selected_rows(self):
        a = np.zeros((4,2,3))
        a[:,:,2] = .12
        a[:,1,0] = .012
        b = a.copy()
        b[:,0,0] = .0003
        b[1,0,0] = -.001
        m = dict(pair=[1,14],rows=[4,6,7],usable=True,ref_mm=[12.]*3,cur_mm=[11.7]*3,
                 action='would_pull',e_out_mm=.3)
        result = diag.analyze(a,b,m,np.stack([a,a]))
        self.assertEqual(result['dominant'],'outer_ray')
        self.assertAlmostEqual(result['error']['outer_ray'],.3)
        self.assertEqual(result['same']['action'],'in_band')
        for replacement in (dict(rows=[4,5,7]),dict(rows=[4,6,6]),dict(rows=[4,7]),
                            dict(pair=[9,22]),dict(e_out_mm=.1),dict(action='in_band')):
            with self.assertRaises(ValueError):
                diag.analyze(a,b,dict(m,**replacement),np.stack([a,a]))

    def test_seven_failures_six_different_material_pairs(self):
        p = HOME/diag.ID
        self.assertEqual(sha(p/'start.json'),'c414c8cc555bab7ba4f0819788fc8b00d1ec446fe7f1991799e284310f31914a')
        self.assertEqual(sha(p/'summary.json'),'dff3cc3b1a5fc60b6a7a2ff47b65bbacc9f4d6ccef0a7a00cb2420260dab65c8')
        spec = diag.plan()
        self.assertEqual(read(p/'start.json'),spec)
        rows = read(p/'scores.json')
        result = diag.summarize(rows,spec)
        self.assertEqual(read(p/'summary.json'),dict(result,start=sha(p/'start.json'),scores=sha(p/'scores.json')))
        self.assertEqual((result['attempts'],result['stops'],result['distinct']),(8,7,6))
        self.assertEqual(result['groups']['after']['largest']['inner_depth'],3)
        self.assertEqual(result['groups']['placement']['largest']['outer_ray'],2)
        self.assertEqual(result['groups']['placement']['histories'],1)
        self.assertFalse(result['authority'] or result['qualification'] or result['new_runs'])
        for field,value in [('dominant','inner_ray'),('rows',[4,5,6])]:
            changed = deepcopy(rows)
            next(iter(changed.values()))['tests']['hd'][field] = value
            with self.assertRaises(ValueError):
                diag.summarize(changed,spec)
        rows.popitem()
        with self.assertRaises(ValueError):
            diag.summarize(rows,spec)


if __name__=='__main__':
    unittest.main()
