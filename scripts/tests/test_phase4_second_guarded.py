"""Only a doubly checked closed adjustment can leave the optical proposal."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_guarded as study
from phase4_second_guarded import read,sha,HOME,baseline,SLOTS,control


class SecondGuardTest(unittest.TestCase):
    def test_paired_failures(self):
        for experiment,pin,bad in ((baseline,'700b3f1a5d78cea5f27ffd08d3eacda312eb3573b2083e1310a6653177ae30bf',1),(study,'6845ef51dea26e8a36476383a85ddb3834d0e4e46c668e4b6609892babca7152',0)):
            folder = HOME/experiment.ID
            plan,lock,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
            self.assertEqual(sha(folder/'summary.json'),pin)
            self.assertEqual(lock['start'],sha(folder/'start.json'))
            self.assertEqual(report,dict(experiment.summarize(rows),scores=sha(folder/'scores.json'),
                                         lock=sha(folder/'lock.json')))
            for file,expected in plan['files'].items():
                self.assertEqual(sha(ROOT/file),expected,file)
            self.assertEqual([report[k] for k in ('slots','current_only','accepted','verified','false_acceptance')],
                             [4,2,1,1-bad,bad])
            self.assertFalse(report['authority'] or report['passed'] or report['qualification'])
            self.assertIsNone(rows[SLOTS[2]])
            self.assertIsNone(rows[SLOTS[3]])
            self.assertTrue(all(t['maximum_deg']>5. for t in rows[SLOTS[1]]['trials']))
            rows[SLOTS[1]]['accepted'] = True
            with self.assertRaises(ValueError):
                experiment.summarize(rows)

    def test_closed_only(self):
        path = dict(start_q=[.1]*6,hypothetical_q=[.2]*6,closed_mm=.15,clearance_mm=.8,travel_mm=2.,loss_mm=0.)
        record = dict(accepted=True,reference='a'*64,proof=dict(digests=['b'*64,'c'*64]),
                      checks=[dict(current=dict(ok=True),reference=dict(ok=True)) for _ in range(2)],
                      start_repeat_mm=.05,repeat_mm=.05,projections=[dict(path,digest=k*64) for k in 'bc'])
        self.assertEqual(control.command(record).tolist(),path['start_q'])
        for key,value in (('travel_mm',2.0001),('loss_mm',.001),('closed_mm',.401),('clearance_mm',.399)):
            copy = deepcopy(record)
            copy['projections'][0][key] = value
            with self.assertRaises(ValueError):
                control.command(copy)
        for group in ('current','reference'):
            copy = deepcopy(record)
            copy['checks'][1][group]['ok'] = False
            with self.assertRaises(ValueError):
                control.command(copy)
        record['reference'] = record['proof']['digests'][0]
        with self.assertRaises(ValueError):
            control.command(record)


if __name__=='__main__':
    unittest.main()
