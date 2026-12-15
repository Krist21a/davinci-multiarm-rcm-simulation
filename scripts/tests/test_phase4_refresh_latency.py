"""Both valid estimates are required on the delayed handoff step."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import phase4_refresh_latency as lag


class Handoff(unittest.TestCase):
    def test_both_sides_of_handoff_and_uninterrupted_horizon(self):
        for d in range(5):
            timing = dict(fixed_mm=[.02]*16,updated_mm=[.01]*8,change_mm=.03,complete=True)
            self.assertTrue(lag.delayed(timing,True,d)['passed'])
            timing['fixed_mm'][8+d] = .05
            self.assertFalse(lag.delayed(timing,True,d)['passed'])
            timing['fixed_mm'][8+d] = .02
            timing['updated_mm'][d] = .05
            self.assertFalse(lag.delayed(timing,True,d)['passed'])
            timing['updated_mm'][d] = .01
            timing['updated_mm'][-1] = .05
            self.assertFalse(lag.delayed(timing,True,d)['passed'])
            timing['updated_mm'][-1] = .01
            timing['fixed_mm'][9+d] = .07
            self.assertTrue(lag.delayed(timing,True,d)['passed'])
            timing['change_mm'] = .05
            self.assertFalse(lag.delayed(timing,True,d)['passed'])

    def test_bad_lag_missing_measurements_and_bad_data(self):
        for tick in (-1,True,1.2,5):
            with self.assertRaises(ValueError):
                lag.delayed({},True,tick)
        for eligible,complete in [(False,True),(True,False)]:
            self.assertFalse(lag.delayed(dict(complete=complete),eligible,0)['passed'])
        for curve in [[0.]*7,[0.]*7+[float('nan')]]:
            with self.assertRaises(ValueError):
                lag.delayed(dict(fixed_mm=[.02]*16,updated_mm=curve,change_mm=.03,complete=True),True,1)


    def test_published_full_delay_grid(self):
        report = lag.HOME/'summary.json'
        self.assertEqual(lag.sha(report),'44c4d4d3bd8aaa4a83ced0af47daa667a89316413f9a942b9ad033f159f54a23')
        data = lag.evaluate()
        self.assertEqual(data,lag.read(report))
        self.assertFalse(data['passed'] or data['online'] or data['qualification']
                         or data['motion_authority'] or data['new_families'])
        for key,limit,counts in [('30',200,[6,6,6,6,6]),('38',100,[6,6,6,4,3])]:
            part = data['windows'][key]
            self.assertEqual(part['contiguous_ms'],limit)
            self.assertEqual([v['held'] for v in part['by_delay']],counts)
            self.assertEqual([v['ms'] for v in part['by_delay']],[0,50,100,150,200])
            self.assertEqual(len(part['items']),6)
            for pair in part['items']:
                self.assertEqual([v['boundary'] for v in pair['cases']],[8,9,10,11,12])
                for row in pair['cases']:
                    self.assertIn(row['first_peak'],range(row['boundary']+1))
                    self.assertIn(row['second_peak'],range(row['boundary'],16))
                    self.assertEqual(row['worst_mm'],max(row['first_max_mm'],row['second_max_mm']))


if __name__ == '__main__':
    unittest.main()
