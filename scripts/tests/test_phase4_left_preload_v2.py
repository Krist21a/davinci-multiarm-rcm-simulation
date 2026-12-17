"""Prove unchanged physical preload and clean withdrawal after intentional opening."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_left_preload_v2 as exp
from test_phase4_left_preload import verify,HOME,audit,SLOTS,read

ROOT = exp.HOME/exp.ID


class Release(unittest.TestCase):
    def test_fresh_release(self):
        result = verify(self,exp,'223c4562aeb4ccadb893a70224b737cc4d89f8fa2a1fa42cc82f55fc516a72c7',
                        '04f2b01f4b70b0502dad8b42dea3123931cee6a1b35b60328549beb9b171d0a9')
        old,new = (read(place/'scores.json') for place in (HOME,ROOT))
        self.assertTrue(result['passed'])
        self.assertEqual(result['released'],4)
        self.assertEqual(result['preload'],read(ROOT/'registration.json')['joint']['preload_sha256'])
        self.assertEqual(exp.sha(HOME/'summary.json'),read(exp.SPEC)['previous'])
        for key in SLOTS:
            self.assertEqual(new[key]['arms'],old[key]['arms'])
            self.assertEqual(new[key]['preload'],old[key]['preload'])
            self.assertEqual(new[key]['clear_samples'],5)
            self.assertFalse(old[key]['released'])
            self.assertTrue(new[key]['released'])

    def test_incomplete_or_weak(self):
        for field,value in (('minimum_deep',2),('retained',2),('transfer_mm',.1),('depth_mm',2.),('slip_mm',.15)):
            rows = read(ROOT/'scores.json')
            rows[SLOTS[1]]['arms']['psm1'][field] = value
            out = audit.summarize(rows)
            self.assertFalse(out['passed'] or out['preload'])
        rows = read(ROOT/'scores.json')
        rows[SLOTS[2]]['clear_samples'] = 4
        with self.assertRaises(ValueError):
            audit.summarize(rows)


if __name__=='__main__':
    unittest.main()
