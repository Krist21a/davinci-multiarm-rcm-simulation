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


class Published(unittest.TestCase):
    def test_recheck_frozen_frames_physical_poses_and_false_acceptances(self):
        root = test.HOME
        summary = read(root/'summary.json')
        self.assertEqual(sha(root/'summary.json'),'f2b7031b9b3bfdf3cd80da11f36bc5aee38b11774044def3a3af05e9925277df')
        self.assertEqual(sha(root/'scores.json'),summary['scores'])
        self.assertEqual(sha(root/'lock.json'),summary['lock'])
        lock = read(root/'lock.json')
        self.assertEqual(lock['start'],sha(root/'start.json'))
        start = read(root/'start.json')
        self.assertEqual(sha(test.SPEC),test.PIN)
        self.assertEqual(start['protocol'],read(test.SPEC))
        self.assertEqual(list(lock['files']),[s+'.json' for s in start['archives']])
        for key,v in start['sources'].items():
            self.assertEqual(sha(ROOT/key),v,key)
        scores = read(root/'scores.json')
        self.assertEqual(list(scores['support']),list(start['archives']))
        rows = scores['rows']
        previous = read(test.fast.prior.HOME/'reference.json')
        self.assertEqual(len({r['sha256'] for r in rows} | {v['image'] for v in previous.values()}),86)
        self.assertEqual(len({r['pixels'] for r in rows} | {v['pixels'] for v in previous.values()}),86)
        computed = test.summarize(rows)
        self.assertTrue(all(summary[k] == v for k,v in computed.items()))
        self.assertTrue(summary['passed'] and summary['retrospective'])
        self.assertFalse(summary['motion_authority'] or summary['new_families']
                         or summary['online'] or summary['qualification'])
        for row in rows:
            self.assertEqual(row['candidate'],row['reference'])
            self.assertLessEqual(row['wall_ns'],100_000_000)
            if row['group'] == 'orientation':
                self.assertTrue(row['physical']['ok'])
            self.assertTrue(readers.decision(row['pose'],row['angle'],row['assisted']['correct'],
                                             row['stage'],row['compatible']))
            if not row['expected']:
                self.assertFalse(row['compatible'] or row['original_compatible'])
                self.assertNotIn('error_mm',row['stage'])
                continue
            self.assertTrue(row['raw']['correct'] and row['assisted']['correct'] and row['stage']['ok'])
            self.assertLess(row['raw']['tip_mm'],.05)
            self.assertLess(max(row['assisted'][k+'_mm'] for k in ('target','tip','vector')),.05)
            self.assertLess(row['stage']['error_mm'],.05)


if __name__ == '__main__':
    unittest.main()
