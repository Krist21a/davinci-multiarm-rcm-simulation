"""Check the fixed-topology replay definition and sealed counts without a simulator."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_stationary_return_screen as screen
from phase4_stationary_return_screen import HOME,ROOT,read,sha,ID,DIRECTIONS,LEVELS


class StationaryReturn(unittest.TestCase):
    def test_registered_pose_return(self):
        p = np.array([np.eye(3,4),np.eye(3,4)])
        p[:,0,3] = [-.025,.025]
        u = np.array([.8,0.,.6])
        for n in LEVELS:
            for k,sign in DIRECTIONS.items():
                poses = screen.trajectory(p,u,n,k)
                self.assertEqual(len(poses),4*n+12)
                self.assertTrue(np.array_equal(poses[::2],poses[1::2]))
                self.assertTrue(np.array_equal(poses[4*n-2:],np.repeat(p[None],14,axis=0)))
                self.assertTrue(np.array_equal(poses[:,:,:,:3],np.repeat(p[None,:,:,:3],len(poses),axis=0)))
                combined = np.concatenate((p[None],poses[1::2][:2*n]))
                self.assertTrue(np.array_equal(combined,combined[::-1]))
                delta = combined[n,:,:,3]-p[:,:,3]
                self.assertTrue(np.allclose(delta,n*.000025*np.outer(sign,u),rtol=0.,atol=1.e-15))
                self.assertLessEqual(np.max(np.linalg.norm(np.diff(combined[:,:,:,3],axis=0),axis=2)),
                                     .0000250000001)
        for kind,n in (('unregistered',6),('hold',1),('hold',24)):
            with self.assertRaises(ValueError):
                screen.trajectory(p,u,n,kind)

    def test_no_evidence_after_alarm(self):
        value = dict(action='in_band',mm=0.,mad=0.)
        spans = dict.fromkeys(screen.STATIONS,value)
        side = dict(deep=2,retained=[1,2,3],drift_mm=.04)
        def sample(i,alarm=False):
            return dict(step=i,loaded=spans,park=spans,stage=spans,psm1=side,psm3=side,
                        alarms=['psm1:weak'] if alarm else [])
        rows = [sample(i) for i in range(1,24)]+[sample(24,True)]
        record = dict(rows=rows,maximum_error_mm=0.)
        self.assertEqual(list(screen.classify(record,6)['observed']),['peak'])
        rows.append(sample(25))
        with self.assertRaises(ValueError):
            screen.classify(record,6)
        with self.assertRaises(ValueError):
            screen.classify(dict(record,rows=rows[:23]),6)

    def test_first_contact_transition(self):
        import phase4_stationary_contact_changes as changes
        root = HOME/ID
        data = read(root/'contact_changes.json')
        self.assertEqual(sha(root/'contact_changes.json'),'9d8d89c02c6dac453c997770141b7dc86cd62d903dfc396095056f6d4136a6b6')
        self.assertEqual(data['source'],sha(Path(changes.__file__)))
        self.assertEqual(data['parent'],sha(root/'summary.json'))
        scores = read(root/'scores.json')
        self.assertEqual(changes.summarize(data['events'],scores),data['summary'])
        self.assertEqual(data['summary']['groups'],{'phase4_visual_resume_v16/195':11,
                                                  'phase4_dual_confirmation_v2/171,172':12})
        self.assertLess(data['summary']['worst_left_mm'],.016)
        for x in data['events']:
            self.assertFalse(x['change']['gained'])
            self.assertEqual(x['change']['deep'],[len(x['change']['lost'])+1,1])
        events = deepcopy(data['events'])
        events[0]['before']['active'] = events[0]['after']['active']
        with self.assertRaises(ValueError):
            changes.summarize(events,scores)
        with self.assertRaises(ValueError):
            changes.summarize(data['events'][1:],scores)

    def test_audited_profiles(self):
        root = HOME/ID
        spec = read(root/'start.json')
        summary = read(root/'summary.json')
        rows = read(root/'scores.json')
        self.assertEqual(sha(root/'start.json'),'b889a6e39e3e6ec7f6b26cee7a5c1a41f69c85af6d4a167e075e79fef3cb3214')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(sha(root/'scores.json'),summary['scores'])
        self.assertEqual(sha(root/'lock.json'),summary['lock'])
        self.assertEqual(list(rows),list(spec['cases']))
        for filename,pin in spec['inputs'].items():
            self.assertEqual(sha(ROOT/filename),pin)
        for folder,pin in spec['parents'].items():
            self.assertEqual(sha(HOME/folder/'summary.json'),pin)
        result = screen.summarize(rows,spec)
        self.assertEqual(dict(result,lock=summary['lock'],scores=summary['scores']),summary)
        self.assertEqual((result['comparisons'],result['cases']),(108,6))
        self.assertFalse(result['authority'] or result['qualification'] or result['new_trials'])
        self.assertLess(result['max_prefix_error_mm'],1.e-6)
        self.assertEqual(sha(root/'summary.json'),'d6c609dccaa613e07e84eba117ddfb024e157e301e6eeaa417990aad5bc7bc0d')
        self.assertEqual(result['origins'],4)
        self.assertEqual(result['completed'],85)
        self.assertEqual(result['materials']['peak'],dict(n=85,normal=19,abnormal=66))
        for m in ('return_pose','after_six','after_twelve'):
            self.assertEqual(result['materials'][m],dict(n=85,normal=85,abnormal=0))
        for c in rows.values():
            for k in LEVELS:
                profiles = c['profiles'][str(k)]
                for name,trial in profiles.items():
                    if trial['alarms']:
                        self.assertEqual(trial['alarms'],['psm1:weak'])
                        self.assertEqual(trial['min_deep'][0],1)
                        self.assertGreaterEqual(trial['min_kept'][0],8)
                        self.assertLess(max(trial['max_drift_mm']),.15)
                        self.assertEqual(DIRECTIONS[name][0],-1)
                        self.assertFalse(trial['observed'])
                    for j,item in trial['observed'].items():
                        for gauge in ('stage','park'):
                            screen.old.validate(dict.fromkeys(screen.STATIONS,item[gauge]))
                        self.assertEqual(screen.moments(k)[j],item['step'])
                        self.assertLess(item['step'],trial['steps']+int(not trial['alarms']))
                        if name=='hold':
                            self.assertTrue(item['normal'])
        for key,value in (('normal',False),('step',13)):
            changed = deepcopy(rows)
            first = next(iter(changed.values()))['profiles']['6']['hold']
            first['observed']['return_pose'][key] = value
            with self.assertRaises(ValueError):
                screen.summarize(changed,spec)


if __name__=='__main__':
    unittest.main()
