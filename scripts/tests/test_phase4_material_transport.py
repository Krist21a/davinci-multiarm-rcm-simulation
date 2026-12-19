"""A contour shift is a measurement, not authority to restore tension."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import phase4_material_transport_audit as study
from phase4_material_transport_audit import eye,HOME,read,sha,SLOTS


def plate(dx=0,right=0):
    rgb = np.zeros((*eye.SHAPE,3),np.uint8)
    z = np.full(eye.SHAPE,.13,np.float32)
    rgb[175:295,595+dx:919+right] = [220,103,120]
    rgb[168:175,595+dx:919+right] = [157,60,70]
    return rgb,z,z>0.


def loaded():
    uv = np.array([[[620.,210.+8*i],[885.,210.+8*i]] for i in range(4)])
    xyz = np.ones((4,2,3))
    xyz[:,:,:2] = (eye.K[2:]-uv)/eye.K[:2]
    return .13*xyz


U = np.array([-1.,0.,0.])


class MaterialTransport(unittest.TestCase):
    def test_both_directions_and_unequal_motion(self):
        a,b = plate(),plate(6,-3)
        ca,cb = eye.contours(a),eye.contours(b)
        for j,px in enumerate((6,-3)):
            p = loaded()[1,j]
            for sign,x,y in ((1,ca,cb),(-1,cb,ca)):
                observations = eye.displacement(x,y,p,U)
                self.assertEqual(len(observations),2)
                for obs in observations:
                    self.assertLess(obs['cycle_px'],.1)
                    self.assertAlmostEqual(obs['mm'],sign*130.*px/eye.K[0],delta=.003)
        summary,moved = eye.propagate(ca,(cb,b),loaded(),U,loaded())
        self.assertTrue(summary['agreed'])
        for v in summary['combined'].values():
            self.assertEqual(v['action'],'would_pull')
            self.assertAlmostEqual(v['mm'],9*130./eye.K[0],delta=.005)
        # A stationary image after the contraction is not a new zero reference.
        held,_ = eye.propagate(cb,(cb,b),moved,U,loaded())
        self.assertEqual(held['combined']['surface']['action'],'would_pull')
        returned,_ = eye.propagate(cb,(ca,a),moved,U,loaded())
        self.assertEqual(returned['combined']['surface']['action'],'in_band')

    def test_missing_depth_motor_edges_and_flat_patches(self):
        a = plate()
        blank = (a[0],np.zeros_like(a[1]),np.zeros_like(a[2]))
        self.assertFalse(any(eye.contours(blank)))
        for first,last in ((a,blank),(blank,a)):
            row,xyz = eye.propagate(eye.contours(first),(eye.contours(last),last),loaded(),U,loaded())
            self.assertFalse(row['agreed'] or xyz.any())
            self.assertEqual(row['combined']['lateral']['action'],'missing')
        rgb = a[0]
        rgb[:] = [220,103,120]
        rgb[:,600:641] = [95,100,115]
        self.assertFalse(any(eye.contours(a)))
        with self.assertRaises(ValueError):
            eye.validate((rgb,blank[1],a[2]))

    def test_one_visible_end_cannot_replace_missing_rows(self):
        a,b = loaded(),loaded()
        b[:2,0] = 0.
        self.assertEqual(eye.measure(a,b)['action'],'missing')
        b[1,0] = a[1,0]
        m = eye.measure(a,b)
        self.assertEqual(m['rows'],[5,6,7])
        self.assertEqual(m['action'],'in_band')
        b[1:,0] -= U*.0003
        self.assertEqual(eye.measure(a,b)['action'],'overstretch_veto')

    def test_sealed_histories_and_no_relaxation_for_missing_inner_edges(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'cf857ddf916254e73c07e082b37c3d8a0184210b83fce81a75ce4b311c06bb5c')
        self.assertEqual(sha(p/'start.json'),'be9e68dd0ae29be57572d782116c0c906991da3e7289bc56f9f4f4bf6d3499d2')
        self.assertEqual(sha(p/'lock.json'),'dfb3eb19ca99c21243cc5dc743e9526c306e91cb8e0fdffdd990c1a8efeea4ac')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'start.json'),study.plan())
        rows = read(p/'scores.json')
        s = study.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,lock=sha(p/'lock.json'),parent=study.PIN,
                                                    scores=sha(p/'scores.json')))
        self.assertEqual((s['n'],s['distinct'],s['missing_depth']),(53,44,65))
        self.assertFalse(any(s['consider'].values()) or s['authority'] or s['new_trials'] or s['qualification'])
        for g in s['groups'].values():
            for k,m in g['scores'].items():
                if k!='recorded':
                    self.assertEqual(m['refused'],g['n'])
        rows[study.LARGE][SLOTS[1]]['frames'].pop()
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_bank_agreement_requires_usable_depth_and_direction(self):
        import phase4_bank_transport as banks
        origin = {k:np.zeros(4) for k in banks.MODES}
        change = dict(corner_mm=.25,left_mm=0.,right_mm=0.,levels=[0,1,2],scatter_mm=[0.]*3)
        decide = lambda v,jaw:banks.hypotheses(v,jaw,origin)['agreement']['state']
        self.assertEqual(decide(change,.23),'would_pull')
        self.assertEqual(decide(change,-.25),'unresolved')
        self.assertEqual(decide(dict(change,right_mm=.20),.23),'unresolved')
        self.assertEqual(decide(dict(change,levels=[0,1]),.23),'unresolved')
        self.assertEqual(decide(dict(change,scatter_mm=[.18,0.,0.]),.23),'unresolved')
        self.assertEqual(decide(dict(change,corner_mm=None),.23),'unresolved')
        self.assertEqual(decide(change,None),'unresolved')
        origin['chord'][:] = -.2
        self.assertEqual(decide(change,.23),'unresolved')

    def test_post_cut_bank_comparison_is_segment_specific(self):
        import phase4_bank_transport_audit as bank
        p = HOME/bank.ID
        self.assertEqual(sha(p/'summary.json'),'1f72fbc00b2817068e04c9ced2c65055672a6fa455067117266541a4b5cd9b7d')
        self.assertEqual(sha(p/'start.json'),'64c3fc41204d0da06697d834053dc14743fa4cddb85434a75b2c747ac52a7a7d')
        self.assertEqual(sha(p/'lock.json'),'01c61abb9daba0ab8f993682cf1b2a9a93bf59e83f186ef861782be4f9fdee94')
        self.assertEqual(read(p/'start.json'),bank.plan())
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        rows = read(p/'scores.json')
        s = bank.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,lock=sha(p/'lock.json'),parent=bank.PIN,
                                                    scores=sha(p/'scores.json')))
        self.assertFalse(any(s['consider'].values()) or s['authority'] or s['new_trials'] or s['qualification'])
        self.assertEqual(s['negative_checks'],82)
        a,b,c = (s['groups'][k] for k in bank.BATCHES)
        self.assertEqual((a['n'],b['n'],c['n']),(20,13,8))
        for m in bank.eye.METHODS:
            self.assertEqual(b['scores'][m]['correct'],13)
            self.assertLess(c['scores'][m]['correct'],c['scores']['recorded']['correct'])
        best = a['scores']['chord_jaw_bank']
        self.assertEqual((best['correct'],best['missed'],best['false_pull']),(18,1,1))
        self.assertEqual(a['agreement']['false_clear'],1)
        rows[bank.SMALL][SLOTS[0]]['frames'][1]['agreement']['state'] = 'would_pull'
        with self.assertRaises(ValueError):
            bank.summarize(rows)

    def test_transfer_counts_exact_histories_including_empty_and_nonconsecutive(self):
        import phase4_bank_transfer_audit as frozen
        p = HOME/frozen.ID
        self.assertEqual(sha(p/'summary.json'),'3559f9077da95b82ab892f13df934a24507f36ca57346c4487b4357b227bc67d')
        self.assertEqual(sha(p/'start.json'),'4834b3ddf4ef978577f23a9eafc3ba79abf7925a1d2f1e7c94fb1ee54e7580f7')
        self.assertEqual(sha(p/'lock.json'),'3f125caeeec0f74003bdd938054a12d177142261cc72ff99eea13da5f33a80b2')
        self.assertEqual(read(p/'start.json'),frozen.plan())
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        rows = read(p/'scores.json')
        s = frozen.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,lock=sha(p/'lock.json'),parent=frozen.PIN,
                                                    scores=sha(p/'scores.json')))
        self.assertEqual((s['empty'],s['negative_checks'],s['overlap']),(10,122,13))
        for name,n,correct in (('overall',61,52),('distinct',14,10),('unseen',1,None)):
            g = s[name]
            self.assertEqual((g['n'],g['scores'][frozen.PRIMARY]['correct'],g['over']),(n,n,0))
            if correct is not None:
                self.assertEqual(g['scores']['recorded']['correct'],correct)
        self.assertFalse(any(s['consider'].values()) or s['authority'] or s['qualification'] or s['new_trials'])
        self.assertEqual(s['overall']['agreement']['missed'],26)
        case = rows['phase4_relax_probe_v8'][SLOTS[-1]]
        self.assertEqual([v['key'] for v in case],['recovery_5'])
        case[0]['key'] = 'recovery_0'
        with self.assertRaises(ValueError):
            frozen.summarize(rows)


if __name__=='__main__':
    unittest.main()
