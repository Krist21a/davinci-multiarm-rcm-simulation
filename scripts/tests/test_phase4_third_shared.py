"""The physical bisector may not retry an optical veto or replace a feasible plan."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests')]
import phase4_third_shared_replay as study
from phase4_third_shared_replay import sha,read,joint


class ThirdShared(unittest.TestCase):
    def test_preserve_baseline_and_guards(self):
        plan = object()
        with patch.object(joint,'ORIGINAL',return_value=plan),patch.object(joint,'joint') as common:
            self.assertIs(joint.physical(),plan)
            common.assert_not_called()
        for reason in ('unconfirmed closed position','single near exposure does not support heading',
                       'changed approach','no common closed pose'):
            with patch.object(joint,'ORIGINAL',side_effect=ValueError(reason)),patch.object(joint,'joint') as common:
                with self.assertRaisesRegex(ValueError,reason):
                    joint.physical()
                common.assert_not_called()
        with self.assertRaises(ValueError):
            joint.alternative({},3)

    def test_joint_first_then_only_one_physical_proposal(self):
        saved = joint.current.PROJECT
        calls = []
        def candidate():
            calls.append(joint.current.PROJECT)
            if len(calls)==1:
                raise ValueError('no shared direction at third joint estimate')
            return 'accepted'
        with patch.object(joint,'ORIGINAL',side_effect=ValueError('no feasible shared blade direction')):
            with patch.object(joint,'joint',side_effect=candidate):
                self.assertEqual(joint.physical(),'accepted')
        self.assertEqual(calls,[saved,joint.projection])
        self.assertIs(joint.current.PROJECT,saved)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'88d53dc09e72ed859d19542710c046329913e7604d61c9abff82867058ca8d9a')
        self.assertEqual(sha(root/'lock.json'),'55651770b671b2618c0e7ac020370e02f37658848db8d836138222af421364d2')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['pairs']),(40,32))
        self.assertEqual((report['modes']['bisector']['ready'],report['modes']['bisector']['passed']),(31,11))
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        target = rows['phase4_visual_resume_v11/probe_3_0']['bisector']
        self.assertFalse(target['passed'])
        self.assertEqual(target['tests'][0]['off_centre'],[[156,180]])
