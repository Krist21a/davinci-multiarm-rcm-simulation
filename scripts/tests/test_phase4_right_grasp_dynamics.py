"""Prescribed-path PBD is screening only. Do not count incomplete pairs or incomplete holds."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('analysis','task','vision','tests')]
import phase4_right_grasp_dynamics as study
from phase4_right_grasp_dynamics import sha,read,engine


class RightDynamics(unittest.TestCase):
    def test_nonduplicated_design(self):
        positions = study.POSITIONS
        self.assertEqual(len(set(map(tuple,positions))),10)
        self.assertEqual(positions[0],list(engine.BASE))
        for depth,shift in positions:
            self.assertLessEqual((depth-2.6)**2+(shift-3.2125)**2,.36+1.e-9)
        with self.assertRaisesRegex(ValueError,'missing runs'):
            study.summarize({})

    def test_pair_must_finish_and_not_trip(self):
        position = study.POSITIONS[1]
        row = dict(last_tick=403,mode='pulse',position_mm=position,alarms=['psm3:slip'],
                   completed=False,supported_mm=.05*24)
        for tick in (402,403):
            row['last_tick'] = tick
            study.review(row,position)
            with self.assertRaisesRegex(ValueError,'final pair'):
                study.review(dict(row,supported_mm=1.25),position)
        with self.assertRaisesRegex(ValueError,'position or cadence'):
            study.review(dict(row,mode='even'),position)

    def test_refuse_early_finish_and_unstable_settle(self):
        position = study.POSITIONS[-1]
        row = dict(last_tick=419,mode='pulse',position_mm=position,alarms=[],completed=True,
                   supported_mm=1.5,retained=[6,7],transfer_mm=[.17,.18],peak_strain=.09,
                   minimum_deep=[3,2],max_drift_mm=[.11,.12])
        study.review(row,position)
        for change in [dict(last_tick=413),dict(minimum_deep=[4,1]),dict(peak_strain=.26),
                       dict(transfer_mm=[.15,.20]),dict(retained=[2,8]),dict(max_drift_mm=[.15,.10])]:
            with self.assertRaises(ValueError):
                study.review(dict(row,**change),position)
        study.review(dict(row,alarms=['psm1:slip'],completed=False),position)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'b534b84cbff8a866f3f59b2fe43215ed4f10d542bbf21654fe6896033abfea4e')
        self.assertEqual(sha(root/'lock.json'),'734deb4cfb3ff141f5d760b28b24582a26258ed0b5f90e0e3acef3f4accef266')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['trials'],report['completed'],report['eligible']),(40,0,0))
        self.assertIsNone(report['selected'])
        self.assertEqual([r['loaded'] for r in report['groups']],[4]*10)
        self.assertEqual(report['groups'][1]['supported_mm'][-2:],[1.5,1.5])
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
