"""The fixed-edge check is diagnostic. No unbound, borderline or tilted blade can pass it."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_entry_challenge_replay as challenge
from phase4_entry_challenge_replay import entry,trial,read,sha


class EntryDecisions(unittest.TestCase):
    def test_challenge_scope_never_contaminates_the_parent_fixture(self):
        before = (entry.fixture.OUT,entry.fixture.SLOTS,entry.fixture.KEYS,entry.fixture.SPEC)
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(trial.plan()['slots'],trial.SLOTS)
        with self.assertRaisesRegex(ValueError,'simulated interruption'):
            with trial.layout():
                self.assertEqual(entry.fixture.OUT,trial.OUT)
                self.assertEqual(entry.fixture.SLOTS,trial.SLOTS)
                self.assertEqual(entry.fixture.KEYS,trial.KEYS)
                self.assertEqual(entry.fixture.POSES,trial.plan()['poses'])
                self.assertEqual(len(entry.fixture.KEYS),8)
                raise ValueError('simulated interruption')
        self.assertEqual(before,(entry.fixture.OUT,entry.fixture.SLOTS,entry.fixture.KEYS,entry.fixture.SPEC))

    def test_ambiguous_reading_is_never_an_alignment_permit(self):
        result = dict(state='unknown',actual='compatible',solver_ok=True,ms=34.,angle_deg=.18,
                      solved_deg=.013,shift_mm=.00001,discrepancy_deg=.08,fk_mm=.006,fk_deg=.08)
        self.assertTrue(challenge.decision('boundary',result,True,dict(ok=True),False))
        self.assertFalse(challenge.decision('boundary',result,True,dict(ok=True),True))
        self.assertFalse(challenge.decision('reference',result,True,dict(ok=True),False))
        self.assertFalse(challenge.decision('boundary',dict(state='unknown'),False,dict(ok=False),False))
        clear = dict(result,state='compatible',angle_deg=.005)
        self.assertTrue(challenge.decision('restored',clear,True,dict(ok=True),True))
        self.assertFalse(challenge.decision('restored',clear,False,dict(ok=True),True))
        self.assertFalse(challenge.decision('translation',clear,True,dict(ok=False),True))
        for k,v in [('solver_ok',False),('ms',200.01),('fk_mm',.0101),('fk_deg',.201),
                    ('shift_mm',.001),('solved_deg',.201),('discrepancy_deg',.101)]:
            self.assertFalse(challenge.decision('restored',dict(clear,**{k:v}),True,dict(ok=True),True))

    def test_both_independent_estimates_are_required_for_compatibility(self):
        for state in ('misaligned','unknown','compatible'):
            for edge,blade in [(None,None),('refused',None),(None,'refused'),('late','late')]:
                image = dict(edge=dict(issue=edge,call={}),blade=dict(issue=blade,call={}),sha256='frame')
                with patch.object(challenge.direction,'orient',return_value=dict(state=state,ok=True)) as angle, \
                        patch.object(challenge.correction,'solve',return_value=dict(ok=True)) as position:
                    row = challenge.estimate((),image,np.zeros(6),np.eye(3))
                self.assertEqual(angle.called,not edge)
                self.assertEqual(position.called,not blade)
                self.assertEqual(row['compatible'],not edge and not blade and state=='compatible')

    def test_angular_negative_needs_a_positive_misalignment_measurement(self):
        bad = dict(state='misaligned',actual='misaligned',solver_ok=True,ms=29.,angle_deg=.75,
                   solved_deg=.009,shift_mm=.00002,discrepancy_deg=.07,fk_mm=.007,fk_deg=.08)
        for pose in challenge.NEGATIVE:
            self.assertTrue(challenge.decision(pose,bad,False,dict(ok=False),False))
            self.assertFalse(challenge.decision(pose,bad,True,dict(ok=True),True))
            self.assertFalse(challenge.decision(pose,dict(bad,state='unknown'),False,dict(ok=False),False))
            self.assertFalse(challenge.decision(pose,dict(bad,actual='compatible'),False,dict(ok=False),False))


class NewClosedPoses(unittest.TestCase):
    def setUp(self):
        self.root = trial.HOME
        self.report = read(self.root/'estimates/summary.json')
        self.data = read(self.root/'estimates/scores.json')

    def test_all_inputs_and_results_sealed(self):
        s = self.report
        self.assertEqual(sha(self.root/'estimates/summary.json'),'0193505b246b4d9a9f083fa35de8f44a189dd24ee44538f50725123d16628373')
        self.assertEqual(s['capture'],sha(self.root/'finish.json'))
        self.assertEqual(sha(self.root/'start.json'),read(self.root/'finish.json')['start'])
        start = read(self.root/'start.json')
        self.assertEqual(start['protocol'],trial.plan())
        for path,digest in start['sources'].items():
            self.assertEqual(sha(ROOT/path),digest,path)
        for folder,key in [('optical','optical'),('estimates','lock')]:
            root = self.root/folder
            self.assertEqual(sha(root/'lock.json'),s[key])
            self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
            self.assertEqual(list(read(root/'lock.json')['files']),trial.SLOTS)
        registration = read(self.root/'optical/start.json')
        self.assertEqual(registration['plan'],trial.PIN)
        self.assertEqual(registration['capture'],s['capture'])
        self.assertEqual(registration['code'],sha(Path(challenge.__file__)))
        self.assertEqual(registration['anchors'],sha(trial.PARENT/'optical-recovery/start.json'))
        self.assertEqual(read(self.root/'estimates/start.json'),dict(optical=s['optical']))
        self.assertEqual(sha(self.root/'estimates/scores.json'),s['scores'])
        self.assertFalse(s['new_families'] or s['qualification'] or s['online'] or s['closure_authority'])
        self.assertTrue(s['passed'])

    def test_recompute_all_decisions_and_keep_the_false_tip_positions(self):
        rows = self.data['rows']
        s = challenge.summarize(rows)
        self.assertTrue(all(self.report[k]==v for k,v in s.items()))
        self.assertEqual((s['total'],s['good'],s['unsafe']),(32,32,0))
        self.assertEqual(sum(r['compatible'] for r in rows),12)
        self.assertEqual(sum(r['blade_issue']=='refused' for r in rows),12)
        self.assertEqual(sum(r['angle']['state']=='unknown' for r in rows),4)
        for r in rows:
            angle = r['angle']
            self.assertTrue(r['physical']['ok'] and r['ok'])
            self.assertEqual(challenge.direction.agreement(angle['angle_deg']),angle['state'])
            self.assertTrue(challenge.decision(r['pose'],angle,r['measured'],r['stage'],r['compatible']))
            self.assertEqual(r['compatible'],r['pose'] in challenge.NORMAL)
            self.assertLessEqual(max(angle['ms'],r['blade_ms']),200.)
            if r['pose'] in challenge.NORMAL:
                self.assertLess(r['stage']['error_mm'],.05)
                self.assertTrue(r['measured'])
            elif r['pose']=='reverse_pitch':
                self.assertIsNone(r['blade_issue'])
                self.assertGreater(r['measurement']['tip_mm'],.05)
                self.assertGreater(r['stage']['error_mm'],.05)
            elif r['pose']=='boundary':
                self.assertTrue(r['measured'])
                self.assertEqual(angle['state'],'unknown')
        with self.assertRaises(ValueError):
            challenge.summarize(rows[:-1])
        changed = [dict(r,compatible=True) if r['pose']=='boundary' else r for r in rows]
        self.assertEqual(challenge.summarize(changed)['unsafe'],4)
        self.assertFalse(challenge.summarize(changed)['passed'])

    def test_two_retractors_stayed_engaged_until_closed_return(self):
        support = self.data['support']
        self.assertEqual(list(support),trial.SLOTS)
        self.assertEqual(sum(r['steps'] for r in support.values()),1052)
        for slot in support.values():
            for arm in entry.ARMS:
                self.assertGreaterEqual(slot[arm]['retained'],3)
                self.assertGreaterEqual(slot[arm]['min_deep_nodes'],2)
                self.assertGreaterEqual(slot[arm]['deepest_mm'],2.5)


if __name__=='__main__':
    unittest.main()
