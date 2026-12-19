"""Neither a moving shaft nor a coupled lip is direct evidence of slip at the hidden jaw."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_side_probe_v1 as exp
from run_phase4_side_probe_v1 import read,sha,HOME,live
import phase4_side_probe_audit as audit
import phase4_side_response as response
from phase4_side_probe_audit import eye,reader


def shutter():
    rgb = np.zeros((960,1280,3),np.uint8)
    z = np.full(rgb.shape[:2],.110,np.float32)
    y,x = np.mgrid[:960,:1280]
    profile = (x%45<15)*6+6*np.sin(x/11.)
    for region,center in ((x<520,320),(x>=940,420)):
        metal = region&(np.abs(y-center)<28+profile)
        tone = (90+22*np.cos(x[metal]*.13)+15*np.sin(y[metal]*.26)).astype(np.uint8)
        rgb[metal] = tone[:,None]+np.array([0,3,17],np.uint8)
    return rgb,z,z>0.


def pose():
    initial = np.stack([np.c_[np.eye(3),[x,0.,.14]] for x in (-.01,.01)])
    return initial,np.array([1.,0.,0.])


class SideProbe(unittest.TestCase):
    def test_fixture_limits_and_counterbalance(self):
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(cfg['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertNotIn('seed_base',cfg)
        self.assertEqual(cfg['orders'],[list(v) for v in live.ORDERS])
        self.assertEqual(cfg['ticks'],[353,354,366,378,379])
        self.assertEqual(cfg['step_m'],-.00005)
        self.assertEqual(exp.previous.live.script(),live.script())
        self.assertEqual(sum(v[0] for v in live.ORDERS),2)
        for order in live.ORDERS:
            items = list(live.trajectory(order))
            self.assertEqual([i for i,_ in items],[order[0]]*6+[order[1]]*6)
            old = np.zeros(2)
            for index,target in items:
                np.testing.assert_allclose(target-old,live.STEP*np.eye(2)[index],atol=1.e-15)
                old = np.array(target)
            np.testing.assert_allclose(old,[-.0003]*2)
        for order in ((1,1),(1,0,1),(2,0)):
            with self.assertRaises(ValueError):
                list(live.trajectory(order))

    def test_fixed_origin_both_tools_and_attitude(self):
        initial,u = pose()
        for bad in ((-.000301,0.),(0.,.0001),(0.,np.nan)):
            with self.assertRaises(ValueError):
                live.goals(initial,u,bad)
        for index,target in live.trajectory((1,0)):
            actual = initial.copy()
            actual[:,:,3] = live.goals(initial,u,target)
            self.assertEqual(live.feedback(initial,u,target,actual)['distance_mm'],[0.,0.])
            wrong = actual.copy()
            wrong[1-index,2,3] += .000011
            with self.assertRaises(ValueError):
                live.feedback(initial,u,target,wrong)
            wrong = actual.copy()
            wrong[index,:,2] *= -1.
            with self.assertRaises(ValueError):
                live.feedback(initial,u,target,wrong)

    def test_one_sided_translations_and_missing_evidence(self):
        reference = shutter()
        src = eye.components(reference)
        self.assertTrue(all(src))
        u = np.array([-1.,0.,0.])
        for i,name in enumerate(eye.SIDES):
            for sign,answer in ((1,'inward'),(-1,'outward')):
                changed = reference[0].copy()
                a = np.s_[:,:640] if not i else np.s_[:,640:]
                bx = (1-2*i)*sign*2
                # The shaft extends outside the frame throughout either translation.
                changed[a] = np.take(changed[a],np.arange(640)-bx,axis=1,mode='clip')
                result = reader.matches(src,eye.components((changed,*reference[1:])),u)
                self.assertEqual(result['missing'],2)
                for side in eye.SIDES:
                    self.assertEqual({r['state'] for r in result['result'][side].values()},
                                     {answer if side==name else 'quiet'})
        blank = eye.components((reference[0],np.zeros_like(reference[1]),np.zeros_like(reference[2])))
        self.assertEqual(blank,[None,None])
        self.assertEqual(eye.compare(src,blank,u)['right']['agreement']['state'],'unresolved')
        with self.assertRaises(ValueError):
            eye.components((reference[0],np.zeros_like(reference[1]),reference[2]))
        with self.assertRaises(ValueError):
            eye.compare(src,src,2*u)

    def test_boundary_peak_and_ambiguous_shaft(self):
        rgb,z,valid = shutter()
        a = eye.components((rgb,z,valid))
        v = a[1]
        b = dict(v,gray=np.roll(v['gray'],9,axis=1),mask=np.roll(v['mask'],9,axis=1))
        self.assertIsNone(eye.correlate(v,b,'outline'))
        rgb[540:595,1010:] = [81,89,101]
        ambiguous = eye.components((rgb,z,valid))
        self.assertIsNone(ambiguous[1])
        self.assertIsNotNone(ambiguous[0])

    def test_coupled_lips_do_not_mean_symmetric_motion(self):
        self.assertEqual(response.labels(dict(left_mm=.23,right_mm=.15,opening_mm=-.08)),
                         dict(arms=['inward','outward'],narrow='quiet'))
        self.assertEqual(response.labels(dict(left_mm=.30,right_mm=None,opening_mm=None)),
                         dict(arms=['unresolved']*2,narrow='unresolved'))
        self.assertEqual(response.labels(dict(left_mm=.09,right_mm=-.09,opening_mm=-.18)),
                         dict(arms=['quiet','quiet'],narrow='inward'))

    def test_independent_two_cut_replay(self):
        p = HOME/exp.ID
        batch,files = read(p/'registration.json'),read(p/'lock.json')
        self.assertEqual(sha(p/'lock.json'),'8518710e962db44297de9a6ce9343d4dbb57e42103bfb752f2ee7a570df49970')
        self.assertEqual(sha(p/'field/lock.json'),'e03517f55f32bab956fb490ea4f7e5006ea52f779a9ae5d54a9a910b41081f7b')
        self.assertEqual(sha(p/'field/summary.json'),'c37f04de0d2c881562c930728170399539f822ebdb8580c9c342ccace2c191e9')
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        self.assertEqual(files['registration.json'],sha(p/'registration.json'))
        self.assertEqual(files['outcomes.json'],sha(p/'outcomes.json'))
        for module in (exp,live,live.relax,live.drive,eye):
            path = Path(module.__file__)
            self.assertEqual(batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()],sha(path))
        for part in ('audit','continuation','chain','field'):
            self.assertEqual(read(p/part/'lock.json')['start'],sha(p/part/'start.json'))
        cfg = read(p/'field/start.json')
        for key,module in (('worker',reader),('scorer',audit),('eye',eye),('support_trace',audit.support)):
            self.assertEqual(cfg[key],sha(Path(module.__file__)))
        self.assertEqual(cfg['physical'],sha(p/'lock.json'))
        self.assertEqual(cfg['pairs'],[list(v) for v in reader.PAIRS])
        rows = read(p/'field/scores.json')
        s = audit.summarize(rows,batch)
        self.assertEqual(read(p/'field/summary.json'),dict(s,lock=sha(p/'field/lock.json'),
            physical=sha(p/'lock.json'),scores=sha(p/'field/scores.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertFalse(s['active_recovery'] or s['complete_cuts'] or s['authority'] or s['qualification'])
        self.assertEqual(s['closures'],[2,2,2,2])
        self.assertEqual((s['observations'],s['off_axis'],s['right_possible']),(20,0,0))
        self.assertEqual((s['comparisons'],s['negative_checks']),(24,48))
        for i,r in enumerate(rows.values()):
            self.assertTrue(r['damage']['exact'] and r['support']['safe'])
            self.assertEqual(r['support']['steps'],379)
            self.assertEqual(r['damage']['lost'],10)
            self.assertEqual(r['field']['motion']['order'],list(live.ORDERS[i]))
            self.assertEqual([v['tick'] for v in r['field']['shots']],list(live.TICKS))
            self.assertEqual(r['field']['prefix'],dict(images=28,identical=28,physical=True,matched=False))
        self.assertEqual((s['matched'],s['verified']),(0,0))
        self.assertFalse(s['physical_passed'] or s['directions_only'])
        for m in s['methods'].values():
            self.assertEqual((m['joint'],m['missing'],m['wrong'],m['opposite_alarms']),(24,0,0,0))
            self.assertEqual([m[t] for t in ('static','single','both')],[[8,8]]*3)
        first = rows[exp.SLOTS[0]]['field']['pairs'][1]
        first['tcp_mm'].reverse()
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)
        first['tcp_mm'].reverse()
        first['result']['left']['agreement']['state'] = 'unsupported'
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)

    def test_prefix_difference_at_exact_instant_only(self):
        import phase4_side_proof as proof
        a = [dict(phase='a',health='stable') for _ in range(354)]
        a[-1]['phase'] = proof.PHASES[0]
        b = [dict(e) for e in a]
        b[-1]['phase'] = proof.PHASES[1]
        proof.tracking(a,b)
        for index,attr,value in [(352,'phase','x'),(353,'phase','other'),(353,'health','slip')]:
            modified = [dict(e) for e in b]
            modified[index][attr] = value
            with self.assertRaises(ValueError):
                proof.tracking(a,modified)
        p = HOME/proof.ID
        self.assertEqual(sha(p/'summary.json'),'d1af73050b759f9752a96f80e2102227a71064e30091369c1a00af0ba2f066ba')
        self.assertEqual(proof.plan(),read(p/'start.json'))
        rows = read(p/'scores.json')
        batch = read(HOME/exp.ID/'registration.json')
        s = proof.summarize(rows,batch)
        self.assertEqual(read(p/'summary.json'),dict(s,scores=sha(p/'scores.json'),protocol=sha(p/'start.json')))
        self.assertEqual((s['original_verified'],s['verified']),(0,4))
        self.assertEqual(s['directions_only'],list(eye.METHODS))
        self.assertTrue(s['post_hoc'] and s['physical_passed'])
        self.assertFalse(s['authority'] or s['qualification'] or s['active_recovery'])
        rows[exp.SLOTS[0]]['field']['motion']['verified'] -= 1
        with self.assertRaises(ValueError):
            proof.summarize(rows,batch)

    def test_separate_aperture_study(self):
        p = HOME/response.ID
        self.assertEqual(sha(p/'summary.json'),'dba89eed4d2d447e3e0243403943fb1078fa2e1bcb4843f7287c8b9c26c8ddd8')
        self.assertEqual(read(p/'start.json'),response.plan())
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(sha(p/'start.json'),'ac2bbedc58f4cb3f195efce4de78fa2c584d94350d4c20d094ba65e48a178266')
        rows = read(p/'scores.json')
        s = response.summarize(rows)
        parent = HOME/exp.ID
        self.assertEqual(read(p/'summary.json'),dict(s,physical=sha(parent/'lock.json'),
            parent=sha(parent/'field/summary.json'),lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        self.assertEqual({k:v['n'] for k,v in s['groups'].items()},dict(left=4,right=4,both=8,still=8))
        self.assertEqual(len(s['unilateral']),8)
        self.assertEqual((s['overall']['unique'],s['overall']['starts']),(23,14))
        self.assertEqual((s['overall']['sides'],s['overall']['gap']['correct'],
                          s['overall']['outer']['correct']),(22,9,23))
        self.assertFalse(s['eligible'])
        rows[exp.SLOTS[0]][1]['expected'].reverse()
        with self.assertRaises(ValueError):
            response.summarize(rows)


if __name__=='__main__':
    unittest.main()
