"""Keep interrupted slots, full blade path, second-stroke cap and sub-0.05 mm score distinct."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_restage as study
from phase4_second_restage import HOME,ID,sha,read,SLOTS


class SecondRestage(unittest.TestCase):
    def test_original_caps_and_archive(self):
        folder = HOME/ID
        plan,lock,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'299c8976ac9df1cb221d55af42daba8833944aaa4eb85326430f862efff405e5')
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        self.assertEqual(report,dict(study.summarize(rows),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
        for file,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual(sha(study.BASE/'summary.json'),plan['parent'])
        self.assertEqual(plan['settings']['3'],[4.75,.25])
        self.assertEqual(read(study.review.reach.DESIGN)['max_advance_mm'],[3,2,2,2])
        self.assertEqual([report[k] for k in ('source_stops','projections','exact','off_centre','verified','joint')],
                         [2,4,4,0,2,1])
        self.assertFalse(report['authority'] or report['passed'] or report['actual_second_bites'])
        for name in SLOTS[:2]:
            for result in rows[name]['projected']:
                self.assertGreater(result['room_mm'],0.)
                self.assertLessEqual(result['travel_mm'],2.)
                self.assertEqual(result['passed'],name==SLOTS[0])
                self.assertTrue(result['intact'] and result['exact'])
        for field,value in (('travel_mm',2.00001),('closed_mm',.401),('room_mm',0.),
                            ('lost',11),('direction',False),('off_centre',[[10,11]])):
            bad = deepcopy(rows)
            bad[SLOTS[0]]['projected'][0][field] = value
            with self.assertRaises(ValueError):
                study.summarize(bad)
        rows[SLOTS[1]]['precise'] = True
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
