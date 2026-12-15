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


if __name__ == '__main__':
    unittest.main()
