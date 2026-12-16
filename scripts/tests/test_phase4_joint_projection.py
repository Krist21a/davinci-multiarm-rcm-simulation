"""Guard exact actuator replay, clock substitution, original refusal and physical clearance."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_joint_projection as study
from phase4_joint_projection import HOME,ID,sha,read

PROOF = HOME/ID


class JointProjection(unittest.TestCase):
    def test_evidence(self):
        plan,lock,rows,report = (read(PROOF/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(PROOF/'summary.json'),'9ad522251303650201733896fa7342e23757fd3f0a34ab443be68532b0307678')
        self.assertEqual(sha(PROOF/'start.json'),lock['start'])
        self.assertEqual(sha(PROOF/'lock.json'),report['lock'])
        self.assertEqual(sha(PROOF/'scores.json'),report['scores'])
        self.assertEqual(plan['transfer'],sha(study.PROOF/'summary.json'))
        self.assertEqual(plan['slots'],study.SLOTS)
        self.assertEqual(plan['stop'],study.STOP)
        self.assertNotIn('/'.join(study.source.MISSING),study.SLOTS)
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        for name,value in study.summary(rows).items():
            self.assertEqual(report[name],value,name)
        self.assertTrue(report['passed'] and report['stopped'])
        self.assertFalse(report['qualification'] or report['authority'] or report['new_families'])
        self.assertEqual((report['verified'],report['arrivals'],report['timely']),(31,30,62))
        for slot,row in rows.items():
            g,n = slot.split('/')
            old = read(HOME/g/'audit/scores.json')[n]
            self.assertEqual(row['projection'],old['opening']['decision']['projection'])
            self.assertEqual(row['physical'],old['stroke']['predicted'])
            self.assertEqual(row['arrival'],old['arrival']['accepted'])
            self.assertGreater(row['margin_mm'],0.)
            self.assertLessEqual(row['projection']['travel_mm'],row['cap_mm'])

    def test_preserve_failures(self):
        records = read(PROOF/'scores.json')
        first = study.SLOTS[0]
        for key,value in (('same',False),('open_ms',200.001),('advanced_ms',None),('arrival',False)):
            rows = deepcopy(records)
            rows[first][key] = value
            self.assertFalse(study.summary(rows)['passed'])
        for key,value in (('intact',False),('off_centre',1),('room_mm',0.),('held_travel_mm',3.001)):
            rows = deepcopy(records)
            rows[first]['physical'][key] = value
            self.assertFalse(study.summary(rows)['passed'])
        records[study.STOP].update(arrival=True,refusal=None)
        self.assertFalse(study.summary(records)['passed'])
        records.pop(study.STOP)
        with self.assertRaises(ValueError):
            study.summary(records)

    def test_charge(self):
        row = dict(ms=150.,digest='token',call=dict(ms=30.,result=dict(digest='token')))
        call = dict(ms=85.,late=False,result=dict(digest='token'))
        self.assertEqual(study.swap(row,call)['ms'],205.)
        self.assertEqual(row['ms'],150.)
        for bad in (dict(call,late=True),dict(call,ms=201.),dict(call,result=dict(digest='other'))):
            with self.assertRaises(ValueError):
                study.swap(row,bad)


if __name__=='__main__':
    unittest.main()
