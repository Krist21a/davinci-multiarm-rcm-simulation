"""Keep the missing exposure, role-specific resets and uncut negative controls in every comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_role_response as study
from phase4_wide_role_response import read,sha


class RoleComparison(unittest.TestCase):
    def test_sealed(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(sha(folder/'summary.json'),'7bd2ca1f1865b0f77f002f9d5071274c8dc845f730423ef553ad34dd54a2f761')
        self.assertEqual(plan['window'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['reference'],[.6,.30])
        self.assertEqual(plan['settings'],[list(x) for x in study.SETTINGS])
        self.assertEqual(plan['pairs'],[list(x) for x in study.NAMES])
        self.assertEqual(plan['controls'],[list(study.negative(*x)) for x in study.NAMES])
        self.assertCountEqual(plan['controls'],plan['pairs'])
        for (a,k),(b,n) in zip(plan['pairs'],plan['controls'],strict=True):
            self.assertNotEqual(a,b)
            self.assertEqual(k,n)
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(report['original_matched'],31)
        self.assertEqual(report['eligible'],[])
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        for entry in report['settings']:
            self.assertEqual((entry['references'],entry['real'],entry['intact']),(32,15,16))
            self.assertEqual(entry['false_progress']+entry['late'],0)
            self.assertEqual(entry['accurate_joint'],8 if entry['setting']==[.5,.2] else 0)
        for key,seq in rows.items():
            if key!='/'.join(study.prior.MISSING):
                self.assertEqual(seq[8]['observed'][1]['accepted'],key.split('/')[1] in study.SLOTS[2:])

    def test_refusals_and_intact_controls_count(self):
        rows = read(study.HOME/study.ID/'scores.json')
        key = next(iter(rows))
        rows[key][8]['uncut'][1]['raw'] = 'TARGET_CERT'
        self.assertEqual(study.summary(rows)['settings'][8]['false_progress'],1)
        rows[key][8]['observed'][1]['ms'] = 200.001
        self.assertEqual(study.summary(rows)['settings'][8]['late'],1)
        for problem in ('order','replacement','reference','missing','control','interval'):
            x = deepcopy(rows)
            pair = x[key][8]
            if problem=='order':
                pair['setting'][1] = .18
            elif problem=='replacement':
                x['/'.join(study.prior.MISSING)][8]['observed'].append(pair['observed'][1])
            elif problem=='reference':
                pair['observed'][0]['accepted'] = False
            elif problem=='control':
                pair['uncut'][1]['accepted'] = True
            elif problem=='interval':
                pair['observed'][1]['accurate'] = True
            else:
                x.pop(key)
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                study.summary(x)


if __name__=='__main__':
    unittest.main()
