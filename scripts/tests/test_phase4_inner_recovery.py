"""New direct readings may only request a pull on a genuinely missing inner station."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_support_resume_v2 as exp
from phase4_inner_recovery import reader,select,optical
from phase4_recovery_hold import observed


def inputs():
    ref = np.zeros((4,4,3))
    ref[:,0,0],ref[:,0,2] = -.011,.120
    ref[:,2,2] = .120
    ref[:,2,1] = ref[:,0,1] = np.arange(4)*.0005
    now = ref.copy()
    now[:,0,0] = -.010
    axis = [1.,0.,0.]
    m = reader.span(ref,now,axis)
    p = reader.local.rays(ref[:,2],optical.HD).tolist()
    candidate = dict(landmarks=[p,p],xyz=[ref[:,2].tolist()]*2,
                     test=dict(width=m,chord=m,counts=[4,4],pull=True,conflicts=[False]*3))
    now[1:3,2] = 0.
    obs = dict(reference=ref.tolist(),current=now.tolist(),jaw=dict(valid=True),jaw_mm=1.,corner_mm=1.,
               corner=reader.missing(),chord=reader.missing(),guarded=reader.missing())
    receipt = dict(result=obs,inner=candidate,u=axis,chord=axis)
    source = dict(points=p,measurement=reader.missing(),facts=dict(xyz=now.tolist()))
    return source,receipt


class InnerRecovery(unittest.TestCase):
    def test_only_pull_no_imputed_normal_or_edits(self):
        s,t = inputs()
        orig = deepcopy((s,t))
        now = select(s,t)
        self.assertEqual(now['mode'],'native_inner')
        action,value,mad = observed(dict(reply=dict(current=now)))
        self.assertEqual(action,'would_pull')
        self.assertAlmostEqual(value,1.)
        self.assertEqual(mad,0.)
        self.assertEqual(orig,(s,t))

    def test_preserve_conflict_dispersion_and_overstretch(self):
        for action in ('overstretch_veto','dispersion','in_band','would_pull'):
            s,t = inputs()
            s['measurement'] = dict(s['measurement'],action=action)
            self.assertEqual(select(s,t),exp.route.prior(s,t))
        for item in ('corner','chord','guarded'):
            s,t = inputs()
            t['result'][item]['action'] = 'overstretch_veto'
            self.assertEqual(select(s,t),exp.route.prior(s,t))
        s,t = inputs()
        t['result']['current'] = t['result']['reference']
        with self.assertRaises(ValueError):
            select(s,t)

    def test_changed_centres_invalid_jaw_and_reversed_motion(self):
        for op in ('ray','jaw','sign','measurement','depth'):
            s,t = inputs()
            if op=='ray':
                t['inner']['landmarks'][1][0][0] += .05
            if op=='jaw':
                t['result']['jaw']['valid'] = False
            if op=='sign':
                t['result']['corner_mm'] = -1.
            if op=='measurement':
                t['inner']['test']['width']['e_out_mm'] = .5
            if op=='depth':
                t['inner']['xyz'][1][0][2] = float('nan')
            with self.assertRaises(ValueError):
                select(s,t)

    def test_scoped_worker_and_pristine_baseline(self):
        original = exp.bridge.transverse
        a,b,c = original.combined,original.select,original.optical
        with exp.route.development():
            self.assertIs(original.combined,exp.route.combined)
            self.assertIs(exp.evaluation.independent.route.optical,optical)
            self.assertIs(exp.evaluation.independent.route.select,select)
        self.assertEqual((original.combined,original.select,original.optical),(a,b,c))
        self.assertIs(exp.route.prior,b)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
