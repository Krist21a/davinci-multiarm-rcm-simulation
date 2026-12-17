"""Profiler clocks do not bypass rollback or mix substeps, calls or route legs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_ecm_profile as study
import test_phase4_ecm_route as previous
from run_phase4_ecm_profile import read,sha


class ControllerClock(unittest.TestCase):
    def test_instrumented_native_rollbacks(self):
        def extension(parity):
            clock = 'local timer=0\nfunction sim.getSystemTime() timer=timer+.001 return timer end\n'
            return clock+study.instrument(study.baseline(parity))
        with patch.object(study.route,'extension',extension):
            previous.RouteTest().test_command_rollback()
        with self.assertRaises(ValueError):
            study.instrument(study.baseline(2)+'\n        local ok=reference(proxy)')

    def test_partition_native_and_filtered(self):
        record = dict(filtered=True,begin=0.,finish=.09,
                      clock=[[(i*10+j)*.001 for j in range(5)] for i in range(9)])
        costs = study.split(record,.091)
        for k in ('binding','boxes','selection','direct'):
            self.assertAlmostEqual(costs[k],9.)
        self.assertAlmostEqual(costs['remaining'],54.)
        self.assertAlmostEqual(costs['total'],90.)
        with self.assertRaises(ValueError):
            study.split(dict(record,filtered=False),.1)
        with self.assertRaises(ValueError):
            study.split(record,.088)
        with self.assertRaises(ValueError):
            study.split(dict(record,clock=record['clock'][1:]),.1)
        for i,j,v in ((0,0,-1.),(1,0,.003),(3,2,float('nan')),(7,4,.081),(8,4,.091)):
            corrupted = deepcopy(record)
            corrupted['clock'][i][j] = v
            with self.assertRaises(ValueError):
                study.split(corrupted,.1)
        native = dict(record,filtered=False,clock=[[r[0]]*4+[r[-1]] for r in record['clock']])
        self.assertAlmostEqual(study.split(native,.091)['direct'],36.)
        self.assertAlmostEqual(study.split(native,.091)['remaining'],54.)

    def test_profile_archive(self):
        folder = study.HOME/study.ID
        b,lock,r,scores = [read(folder/(k+'.json')) for k in ('registration','lock','summary','scores')]
        self.assertEqual(sha(folder/'summary.json'),'f37abe04bac39048a609fa5691834e35aec1564ddc80b76f03e0f8df8130209a')
        self.assertEqual(sha(folder/'lock.json'),r['lock'])
        self.assertEqual(sha(folder/'scores.json'),r['scores'])
        self.assertEqual(b['comparison']['parent'],sha(study.BASE/'summary.json'))
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(sha(folder/key),lock[key])
        self.assertEqual(read(folder/'outcomes.json'),dict.fromkeys(study.SLOTS,'completed'))
        for k,v in b['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        proof = read(study.PROOF)
        native = study.scene.simtools.refreshed_controller_source(proof['prefix']+study.source.MARK,tissue=True)
        self.assertEqual([study.source.digest(study.staged(native,'stock',i)) for i in range(3)],
                         b['comparison']['controllers'])
        self.assertTrue(r['passed'] and r['physical'] and r['profile_complete'])
        self.assertFalse(r['authority'] or r['qualification'] or r['new_families'])
        self.assertEqual((r['states'],r['filtered_states'],r['retained'],r['commands']),(576,288,16920,64))
        self.assertEqual(r,dict(study.summarize(scores),lock=r['lock'],scores=r['scores']))
        for key in ('native','filtered'):
            m = r['profile_ms'][key]
            self.assertAlmostEqual(m['total']['mean'],sum(m[f]['mean'] for f in study.FIELDS))
        bad = deepcopy(scores)
        bad[study.SLOTS[0]]['trips'][0]['costs'][0]['remaining'] += .002
        with self.assertRaises(ValueError):
            study.summarize(bad)
        scores[study.SLOTS[-1]]['trips'].pop()
        with self.assertRaises(ValueError):
            study.summarize(scores)


if __name__=='__main__':
    unittest.main()
