"""Keep functional outcomes independent of the original optical refusals."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_outcome as outcome
import phase4_functional_paths as common
from phase4_second_outcome import HOME,read,sha,SLOTS

ARCHIVE = HOME/outcome.ID


class SecondOutcome(unittest.TestCase):
    def test_fixed_strokes(self):
        self.assertEqual(read(ARCHIVE/'start.json'),outcome.registration())
        self.assertEqual(sha(ARCHIVE/'summary.json'),'f0767948e2a6f844aa09c1ccd21884603d5ea70f734075844c9f161804081f31')
        self.assertEqual(sha(ARCHIVE/'lock.json'),'1dc8822cceaf0f380b6a965a22aaab616f3e7443a2aa9f121a166729914f09ab')
        self.assertEqual(read(ARCHIVE/'lock.json')['start'],sha(ARCHIVE/'start.json'))
        rows = read(ARCHIVE/'scores.json')
        report = outcome.summarize(rows)
        self.assertEqual(read(ARCHIVE/'summary.json'),dict(report,scores=sha(ARCHIVE/'scores.json'),
                                                          lock=sha(ARCHIVE/'lock.json')))
        self.assertFalse(report['direct_feasible'] or report['authority'] or report['qualification']
                         or report['actual_second_bites'])
        self.assertTrue(report['static_only'])
        for key,expected in zip(outcome.PHASES,([8,16,13,3,9,4],[5,10,10,0,6,3],[1,2,2,0,2,1]),strict=True):
            group = report['groups'][key]
            self.assertEqual([group[k] for k in ('pairs','frames','exact','off_centre','verified','both')],
                             expected)
        for group in outcome.GROUPS:
            source = read(HOME/group.ID/'continuation/scores.json')
            for n in SLOTS:
                row = rows[group.ID+'/'+n]
                self.assertEqual(row['original_stop'],source[n]['error'])
                self.assertEqual(row['original_errors_mm'],[v['error_mm'] for v in source[n]['targets'].values()])
                self.assertEqual('near' in row,source[n]['continuation']['issued'])
                self.assertEqual('held' in row,source[n].get('adjustment',{}).get('issued',False))
        actual = rows[outcome.NAMES[-1]]
        self.assertEqual(actual['original_stop'],'adjusted pose refused')
        self.assertGreater(actual['original_errors_mm'][-1],.05)
        self.assertTrue(all(v['passed'] for v in actual['held']))
        self.assertTrue(all(v['passed'] for v in rows[outcome.NAMES[-2]]['near']))

    def test_no_credit_for_collateral_damage_or_missing_view(self):
        rows = read(ARCHIVE/'scores.json')
        for key,value in (('ready',False),('aligned',False),('intact',False),('room_mm',0.),
                          ('off_centre',[[10,11]]),('travel_mm',2.5)):
            changed = deepcopy(rows)
            changed[outcome.NAMES[-1]]['held'][0][key] = value
            with self.assertRaisesRegex(ValueError,'invalid static credit'):
                outcome.summarize(changed)
        rows[outcome.NAMES[-1]]['held'].pop()
        with self.assertRaisesRegex(ValueError,'missing pairs'):
            outcome.summarize(rows)


class CommonPath(unittest.TestCase):
    def test_same_closed_path(self):
        root = HOME/common.ID
        self.assertEqual(common.registration(),read(root/'start.json'))
        self.assertEqual(sha(root/'summary.json'),'9f769951b042446d56be6dd831d2e05ff75c7d5615a0af306711c038ec4b678f')
        self.assertEqual(sha(root/'lock.json'),'1c3affbd6de7c50f02653c878a3d30b28911716a180069a7190535c450d09959')
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        rows = read(root/'scores.json')
        report = common.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,scores=sha(root/'scores.json'),
                                                        lock=sha(root/'lock.json')))
        self.assertEqual([report[k] for k in ('histories','approaches','observed_near','closed_starts',
                                              'corroborated','unsupported','original_approach_disagreements')],
                         [8,8,5,3,3,0,3])
        self.assertFalse(report['online'] or report['actual_second_bites'] or
                         report['authority'] or report['qualification'])
        self.assertFalse(rows[common.NAMES[-2]]['start']['comparison']['precise_proposal'])
        for name,v in rows.items():
            self.assertGreaterEqual(v['approach']['min_clearance_mm'],.40)
            if not v['near_available']:
                self.assertNotIn('start',v)
            elif 'start' in v:
                self.assertTrue(v['corroborated'])
                self.assertGreaterEqual(v['start']['min_clearance_mm'],.40)
                self.assertLessEqual(v['start']['travel_mm'],.40)
                self.assertNotIn('hypothetical_q',v['start'])
            else:
                self.assertEqual(v['refusal'],'no common blade direction')
        rows[common.NAMES[2]]['corroborated'] = True
        with self.assertRaisesRegex(ValueError,'wrong decision history'):
            common.summarize(rows)

    def test_rejects_stale_or_moving_pair(self):
        from unittest.mock import patch
        import numpy as np
        station = dict(cam_R=np.eye(3),cam_t=np.zeros(3))
        first = dict(digest='a'*64,q=[0.]*6,stamp=1.,shutter=dict(sensor=1,serial=11),
                     steps=248,consumed=True)
        current = dict(first,digest='b'*64,stamp=1.05,steps=249,shutter=dict(sensor=1,serial=12))
        for change in (dict(digest=first['digest']),dict(stamp=1.),dict(q=[.1]*6),
                       dict(shutter=dict(sensor=2,serial=12))):
            with patch.object(common.policy.path,'reading') as reader:
                with self.assertRaisesRegex(ValueError,'stale or moving'):
                    common.policy.measurements([None,None],[first,dict(current,**change)],station,None,False)
                reader.assert_not_called()


if __name__=='__main__':
    unittest.main()
