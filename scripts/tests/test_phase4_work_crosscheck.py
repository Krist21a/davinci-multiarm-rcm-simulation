"""Only the expected positive poses may produce usable WORK estimates."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_work_crosscheck as test
from phase4_work_crosscheck import read, sha, readers


def fixture():
    rows = []
    poses = list(readers.trial.plan()['poses'])
    for group,folder,keys in test.groups():
        for i,key in enumerate(keys):
            pose = poses[i] if group == 'orientation' else 'reference'
            label = readers.expected(pose)
            accepted = label == 'compatible'
            rows.append(dict(group=group,slot=folder.name,key=key,pose=pose,sha256=str(len(rows)),
                             pixels=str(len(rows)),angle=dict(ms=70.,state=label,issue=None,solver_ok=True),
                             ok=True,compatible=accepted,expected=accepted,wall_ns=100_000_000,
                             blade_ms=80.,reference_ms=[60.,110.],candidate='one',reference='one'))
    return rows


class Refusal(unittest.TestCase):
    def test_no_false_acceptance_or_missing_decision(self):
        self.assertTrue(test.summarize(fixture())['passed'])
        for i in (2,3,4,5,6):
            data = fixture()
            data[i]['compatible'] = True
            report = test.summarize(data)
            self.assertEqual(report['incorrect'],1)
            self.assertFalse(report['passed'])
        for key,value in [('state','unknown'),('issue','late'),('ms',200.01),('solver_ok',False)]:
            data = fixture()
            data[2]['angle'][key] = value
            self.assertFalse(test.summarize(data)['spatial'])

    def test_timing_equivalence_and_eligibility_are_separate(self):
        for key,value in [('wall_ns',100_000_001),('reference','other'),('compatible',False),
                          ('reference_ms',[200.1,1.])]:
            data = fixture()
            data[0][key] = value
            info = test.summarize(data)
            self.assertFalse(info['passed'])
            self.assertEqual(info['spatial'],key in ('wall_ns','reference'))
        data = fixture()
        for rows in (data[:-1], data[::-1], data[1:]+data[:1]):
            with self.assertRaises(ValueError):
                test.summarize(rows)
        data[4]['pixels'] = data[0]['pixels']
        with self.assertRaises(ValueError):
            test.summarize(data)


if __name__ == '__main__':
    unittest.main()
