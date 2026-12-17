"""Replay logged optical paths and tie both readers to the same two reference series."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_route_reference as trace
from phase4_route_reference import read,sha,HOME,SLOTS


class RouteReferences(unittest.TestCase):
    def test_two_readers(self):
        base = HOME/trace.ID
        plan,lock,obs,scores,report = [read(base/(key+'.json')) for key in
                                      ('start','lock','observations','scores','summary')]
        self.assertEqual(sha(base/'summary.json'),'290a9960e0da421a82d1cca3922ab5daecfc5b8b559148f98159f86633b299c4')
        self.assertEqual(sha(base/'lock.json'),report['lock'])
        self.assertEqual(sha(base/'scores.json'),report['scores'])
        self.assertEqual(lock,{k:sha(base/(k+'.json')) for k in ('start','observations')})
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(plan['series'],[t.ID for t in trace.STUDIES])
        live = {k:{name:s['live'] for name,s in v.items()} for k,v in scores.items()}
        for k,slots in live.items():
            audit = read(HOME/k/'audit/scores.json')
            for name,info in slots.items():
                row = audit[name]['binding']
                self.assertEqual((info['action'],info['reason'],info['matched']),
                                 (row['wide'],row['reason'],row['matched']))
        self.assertEqual(trace.compare(plan,obs,live),scores)
        self.assertEqual(dict(trace.summary(scores),lock=report['lock'],scores=report['scores']),report)
        self.assertEqual([report[k] for k in ('count','shifted','native','calibrated','recovered','lost')],
                         [8,3,6,7,1,0])
        key = trace.current.ID
        failed = scores[key][SLOTS[3]]
        self.assertEqual(failed['native'],failed['calibrated'])
        self.assertEqual(failed['calibrated']['failed'][0]['sample'],[634,480])
        self.assertFalse(scores[key][SLOTS[0]]['native']['accepted'])
        self.assertTrue(scores[key][SLOTS[0]]['calibrated']['accepted'])
        for edit in (dict(offset=[184,192]),dict(accepted=True),dict(reason='intact_bilateral')):
            bad = deepcopy(obs)
            bad['calibrated'][key][SLOTS[-1]].update(edit)
            with self.assertRaises(ValueError):
                trace.compare(plan,bad,live)
        live[key][SLOTS[0]]['seed'] -= 4
        with self.assertRaises(ValueError):
            trace.compare(plan,obs,live)


if __name__=='__main__':
    unittest.main()
