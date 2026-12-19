"""A split observation can evaluate the recovery without changing a single motion."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_split_recovery_v1 as exp
from run_phase4_split_recovery_v1 import read,sha,HOME,SLOTS
import phase4_split_recovery_audit as audit
from phase4_split_recovery_audit import reader,fusion


def example():
    def measure(x):
        v = dict(mm=x,state=fusion.direction(x))
        if x is not None:
            sample = dict(score=.97,coverage=.95)
            v.update(cycle_px=.01,forward=sample,reverse=sample)
        return v
    def record(x):
        return dict(ms=23.,readings=[measure(x),measure(x)])
    wide = dict(images=[str(i) for i in range(5)],results={})
    trace = [0.,1.5,.9,.3,0.]
    for k in ('9','24'):
        pairs = [dict(record(trace[j]-trace[i]),i=i,j=j) for i,j in reader.pairs(5)]
        wide['results'][k] = dict(pairs=pairs,controls=[record(None) for _ in range(4)])
    return wide,trace


class SplitRecovery(unittest.TestCase):
    def test_clocks_are_separate_from_the_action(self):
        d = dict(recovery=dict(observed=['recovery_0']),
                 recovery_0=dict(steps=414,consumed=True,decision=dict(requested_m=.0006,
                     transition='RECOVER_TENSION',clock=dict(ms=199.),all_timely_200_ms=True)))
        old = deepcopy(audit.requests(d))
        r = d['recovery_0']['decision']
        r.update(clock=dict(ms=241.),all_timely_200_ms=False)
        self.assertEqual(audit.requests(d),old)
        r.update(requested_m=.0003)
        self.assertNotEqual(audit.requests(d),old)

    def test_park_and_outward_are_different(self):
        wide,trace = example()
        first = audit.estimates(wide,trace)
        self.assertEqual(len(first),7)
        self.assertEqual(first[1]['split24']['direction'],['inward']*2)
        self.assertEqual(first[2]['split24']['direction'],['outward']*2)
        self.assertEqual(first[-2]['split24']['direction'],['quiet']*2)
        self.assertEqual(first[-1]['split24']['direction'],['outward']*2)
        self.assertEqual(first,audit.estimates(wide,trace+[100.]))
        trace[-1] = None
        updated = audit.estimates(wide,trace)
        self.assertEqual(updated[:-2],first[:-2])
        self.assertEqual(updated[-1]['split24']['direction'],['unresolved','outward'])
        self.assertEqual(updated[-1]['wide24'],first[-1]['wide24'])
        with self.assertRaises(ValueError):
            audit.estimates(wide,trace[:-1])

    def test_missing_or_extra_observations(self):
        hd = ['recovery_'+str(i) for i in range(5)]
        d = dict(recovery=dict(observed=hd))
        for k,h in zip(audit.KEYS,['second_park',*hd[:4]],strict=True):
            d[k] = dict(hd=h)
        self.assertEqual(audit.paired_keys(d),(list(audit.KEYS),hd))
        d[audit.KEYS[-1]]['hd'] = hd[-1]
        with self.assertRaises(ValueError):
            audit.paired_keys(d)
        for n in (0,1,6):
            with self.assertRaises(ValueError):
                reader.pairs(n)
        wide,t = example()
        corrupt = deepcopy(wide)
        corrupt['results']['24']['controls'][0] = corrupt['results']['24']['pairs'][1]
        with self.assertRaises(ValueError):
            audit.estimates(corrupt,t)
        wide['results']['9']['pairs'].pop()
        with self.assertRaises(ValueError):
            audit.estimates(wide,t)

    def test_no_credit_for_unreadable_motion(self):
        r = dict(tcp=[-.3,-.3],split24=dict(mm=[None,.25],direction=['unresolved','inward']))
        s = audit.directions([r],'split24','tcp')
        self.assertEqual((s['measured'],s['missing'],s['wrong'],s['joint']),(1,1,1,0))
        self.assertEqual(s['outward'],dict(n=1,joint=0))
        self.assertAlmostEqual(s['mae_mm'],.55)
        r['split24']['direction'][0] = 'outward'
        with self.assertRaises(ValueError):
            audit.directions([r],'split24','tcp')

    def test_blank_and_one_sided_texture(self):
        mask = np.zeros((220,320),bool)
        mask[60:130,85:220] = True
        rng = np.random.default_rng(100)
        f = dict(mask=mask,gray=rng.random(mask.shape,dtype=np.float32)*255,
                 depth=.092,box=[73,48,232,142])
        blank = dict(f,gray=np.zeros_like(f['gray']))
        for first,last in (([None,f],[f,f]),([blank,f],[f,f]),([f,f],[blank,f])):
            row = reader.measure(first,last,np.array([-1.,0.,0.]))
            self.assertEqual([v['state'] for v in row['readings']],['unresolved','quiet'])
            self.assertIsNone(row['readings'][0]['mm'])

    def test_archived_active_recovery_and_camera_identity(self):
        p = HOME/exp.ID
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(sha(p/'lock.json'),'ba6cd9ff6c6660b87c7a3fe258b42f218b36d8533183916d79be743839cf534b')
        self.assertEqual(sha(p/'recovery/lock.json'),'769b69308c2502a2201d6fd1125a9abb34eb593aa8ec077e787bca6e6eceefd6')
        self.assertEqual(sha(p/'recovery/summary.json'),'68c0a8acfdf1b66763aacb0cc12046125705d93bbe7d6b8d58367b6daa4912d8')
        self.assertEqual(sha(p/'views/lock.json'),'18a49db6f97b900b9b062bfc01136b31ddb1e9df11d07227ea59863acca943fe')
        self.assertEqual(sha(p/'views/summary.json'),'f6f73e2eb8f0c54213a1ce8c5564cddf547b2e8d7617ec4e62d6717584a15cac')
        for part in ('audit','continuation','chain','recovery','views'):
            self.assertEqual(read(p/part/'lock.json')['start'],sha(p/part/'start.json'))
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(read(p/'lock.json')[name],sha(p/name))
        batch = read(p/'registration.json')
        self.assertEqual(batch['binding']['split_recovery'],cfg)
        original = HOME/exp.paired.ID
        self.assertEqual(cfg['baseline'],sha(original/'recovery/summary.json'))
        self.assertEqual(batch['binding']['relax_protocol'],read(original/'registration.json')['binding']['relax_protocol'])
        self.assertEqual(batch['closed_stage']['seed_base'],4241228)
        for m in (exp,exp.field,exp.paired,exp.bridge,exp.evaluation,exp.field.packet,exp.field.camera):
            path = Path(m.__file__)
            self.assertEqual(sha(path),batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()])
        plan = read(p/'views/start.json')
        self.assertEqual(plan['protocol'],cfg)
        self.assertEqual(plan['physical'],sha(p/'lock.json'))
        self.assertEqual(plan['recovery'],sha(p/'recovery/lock.json'))
        self.assertTrue(all(sha(exp.ROOT/f)==v for f,v in plan['sources'].items()))
        q = p/'recovery'
        earlier = read(original/'recovery/summary.json')
        actual = read(q/'summary.json')
        self.assertEqual(actual,dict(exp.evaluation.summarize(read(q/'scores.json'),batch),
            physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),scores=sha(q/'scores.json'),
            scorer=sha(Path(exp.independent.__file__)),timing=sha(Path(exp.independent.timing.__file__))))
        for name in ('steps','refused','exact','closures','active_requests','incorrect_requests',
                     'injected','resumed','confirmed','complete_cuts','verified'):
            self.assertEqual(earlier[name],actual[name])
        self.assertEqual((actual['steps'],actual['exact'],actual['active_requests'],actual['verified']),(1914,10,6,0))

    def test_archived_observations(self):
        p = HOME/exp.ID
        q = p/'views'
        rows = read(q/'scores.json')
        s = audit.summarize(rows)
        self.assertEqual(read(q/'summary.json'),dict(s,physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),
            scores=sha(q/'scores.json'),original=sha(p/'recovery/summary.json')))
        self.assertEqual((s['wide'],s['hd'],s['unique_pairs'],s['wide_controls'],s['hd_controls']),(16,13,20,64,26))
        self.assertEqual((s['steps'],s['matched'],s['repeated'],s['reproduced']),(1914,4,13,13))
        self.assertTrue(s['complete_pairing'])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for name in ('park','adjacent'):
            self.assertEqual(s['direction'][name]['tcp']['split24']['n'],12)
        self.assertEqual(s['direction']['adjacent']['tcp']['split24']['outward']['n'],6)
        self.assertEqual(s['width']['candidate']['needed'],6)
        r = rows[SLOTS[1]]
        self.assertEqual(r['ticks'],[353,414,439,464,483])
        r['pairs'][0]['last'] = 353
        with self.assertRaises(ValueError):
            audit.summarize(rows)
        rows = read(q/'scores.json')
        rows[SLOTS[0]]['proof']['flags']['tcp'] = False
        with self.assertRaises(ValueError):
            audit.summarize(rows)


if __name__=='__main__':
    unittest.main()
