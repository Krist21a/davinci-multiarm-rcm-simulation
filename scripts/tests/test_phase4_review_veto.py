"""Q5 control-flow tests. All exposures and motions here are artificial."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/name) for name in ('tests','task','vision','learn')]
import test_stage2_s2c_v3_6 as legacy
import phase4_dual_review as host
from phase4_review_veto import Veto,fsm,optics

MODELS,CFG = host.parameters()
STEPS = (0,3,5,7,9)
AXIS = np.array([0.,0.,1.])
HINGE = np.array([1.,0.,0.])


def example(i):
    prefix = STEPS[i]
    tick = 20+10*i
    status = 'UNCUT' if not i else 'TARGET_CERT' if i == 4 else 'BELOW_CERT'
    work = dict(tag='closed_secondary' if i else 'entrance_work_ref',closures=i,tick=tick-1,mm=prefix)
    row = dict(state='READ',action=status,raw_action=status,certificate=status,
               epoch=7+i,tick=tick,reference=not i,tag='review' if i else 'review_ref',
               closed=True,attempt_at_pause=1,retry_cause=None,s_hat_mm=prefix or None,
               interval_mm=[prefix-.1,prefix+.1] if i else None,post_bite_mm=None,
               wall_ms=50.,observer_wall_ms=40.,ready_to_reply_ms=60.)
    mm = (prefix-CFG['line'][1])/CFG['line'][0] if i else None
    name = CFG['variant']
    features = [0.]*16
    vec = optics.descriptor(features,features if i else None,name)
    obs = dict(prefix=prefix,wall='FULL' if i else 'UNCUT',initial=not i,bound=True,
               previous_supported=i > 1,mm=mm,banks_mm=[mm,mm] if i else None,
               features=features,probabilities={name:optics.probability(MODELS[name],vec)},
               digest=str(2*i+1)*64)
    obs.update(optics.decide(obs,CFG))
    return dict(row=row,work=work,post=None,closures=i,token=(7+i,tick),wide_hash=str(2*i)*64,
                narrow_hash=obs['digest'],call=dict(ms=89.,ready_ms=120.,late=False,result=obs))


def advance(gate,room=.02):
    return gate.advance_amount(gate.last.primary,np.zeros(3),AXIS,AXIS*.01,room)


def through(n):
    gate = Veto(MODELS,CFG)
    for i in range(n):
        gate.reconcile(**example(i))
        advance(gate)
    return gate


class ReviewTests(unittest.TestCase):
    def test_upper_bound_never_extends_original_step_or_clearance(self):
        gate = through(0)
        for i,expected in enumerate((.003,.002,.002,.001953)):
            gate.reconcile(**example(i))
            self.assertAlmostEqual(advance(gate),expected)
        self.assertEqual(gate.reconcile(**example(4)).status,'TARGET_CERT')
        with self.assertRaises(fsm.Stop):
            advance(gate)
        gate = through(3)
        pair = example(3)
        pair['row']['interval_mm'] = [6.1,7.9]
        gate.reconcile(**pair)
        self.assertAlmostEqual(advance(gate),.0016)
        gate = through(3)
        gate.reconcile(**example(3))
        self.assertAlmostEqual(advance(gate,.001),.00085)
        with self.assertRaises(fsm.Stop):
            advance(gate)

    def test_bad_terminal_latches_even_after_good_reply(self):
        cases = [('row',dict(attempt_at_pause=2)),('row',dict(retry_cause='timeout')),
                 ('row',dict(raw_action='UNKNOWN')),('row',dict(certificate='UNKNOWN')),
                 ('row',dict(closed=False)),('row',dict(tick=59)),('row',dict(wall_ms=float('nan'))),
                 ('row',dict(ready_to_reply_ms=200.01)),('row',dict(observer_wall_ms=201)),
                 ('row',dict(interval_mm=[8.5,9.])),('row',dict(interval_mm=[8.7,9.3])),
                 ('row',dict(interval_mm=[9.3,9.4],s_hat_mm=9.35)),
                 ('work',dict(tick=50)),('work',dict(mm=8.19)),('work',dict(mm=None)),
                 ('work',dict(closures=2)),('work',dict(tag='post_bite_view')),
                 ('call',dict(ready_ms=200.001)),('call',dict(late=True)),('call',dict(ms=-1)),
                 ('obs',dict(wall='PARTIAL',prefix=8)),('obs',dict(head='partial')),
                 ('obs',dict(candidate=False)),('obs',dict(decision='UNKNOWN')),
                 ('obs',dict(previous_supported=False)),('obs',dict(features=[5.]*16)),
                 ('obs',dict(bound=False)),('obs',dict(digest='0'*64)),
                 ('obs',dict(banks_mm=[8.1,9.9])),('obs',dict(bounds_mm=[8.9,9.1])),
                 ('args',dict(wide_hash='4'*64)),('args',dict(closures=6)),('args',dict(token=(10,60)))]
        for target,changes in cases:
            with self.subTest(target=target,changes=changes):
                gate = through(4)
                pair = example(4)
                obj = {'obs':pair['call']['result'],'args':pair}.get(target,pair.get(target))
                obj.update(changes)
                with self.assertRaises(fsm.Stop):
                    gate.reconcile(**pair)
                with self.assertRaises(fsm.Stop):
                    gate.reconcile(**example(4))
                self.assertEqual(gate.phase,'stopped')

    def test_no_extra_cut_after_partial_or_disagreement(self):
        for cause in ('partial','post','wide','missing','reused','unknown','repeat'):
            with self.subTest(cause=cause):
                gate = through(4)
                pair = example(4)
                obs = pair['call']['result']
                if cause == 'partial':
                    obs.update(wall='PARTIAL',prefix=8)
                    obs.update(optics.decide(obs,CFG))
                if cause == 'post':
                    pair['post'] = pair['row']['post_bite_mm'] = 7.9
                if cause == 'wide':
                    pair['row'].update(action='BELOW_CERT',raw_action='BELOW_CERT',certificate='BELOW_CERT',
                                       s_hat_mm=8.8,interval_mm=[8.7,8.9])
                if cause == 'missing':
                    del obs['features']
                if cause == 'reused':
                    pair['narrow_hash'] = obs['digest'] = '7'*64
                if cause == 'unknown':
                    pair['row'].update(action='UNKNOWN',raw_action='UNKNOWN',certificate='UNKNOWN')
                if cause == 'repeat':
                    pair = example(3)
                with self.assertRaises(fsm.Stop):
                    gate.reconcile(**pair)
                with self.assertRaises(fsm.Stop):
                    advance(gate)

    def test_no_reference_or_skipped_advance(self):
        with self.assertRaises(fsm.Stop):
            through(0).reconcile(**example(1))
        gate = through(0)
        gate.reconcile(**example(0))
        with self.assertRaises(fsm.Stop):
            gate.reconcile(**example(1))


class Harness:
    """Drive the unchanged v3.6 control loop with fake sensors and no simulator."""
    def __init__(self,stack):
        self.h = legacy.read_harness([example(i)['row'] for i in range(5)])
        st = self.st = self.h.st
        w = st.w
        w.cam,w.far,w.markers,w.args = 2,.30,False,SimpleNamespace(printed=False)
        w.green = {a:dict(alias=a+'_tool_tip_visual',after=[0,0,1,0]) for a in ('psm1','psm2','psm3')}
        w.by = {x['alias']:i for i,x in enumerate(w.green.values())}
        w.sim = SimpleNamespace(getSimulationTime=lambda:w.ticks*.05,objectspecialproperty_renderable=1,
                                getObjectSpecialProperty=lambda h:0,getObjectInt32Param=lambda h,k:k,
                                objintparam_visibility_layer=0,shapeintparam_static=1,shapeintparam_respondable=0)
        request = st.pipe.request
        def reply(msg):
            out = request(msg)
            if 'action' in out:
                out['certificate'] = out['action']
            return out
        st.pipe.request = reply
        self.moves,self.withdrawals = [],[]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.host = host.ReviewHost(st,self,self,Veto(MODELS,CFG),pool,None,None)
        self.change = lambda i,obs:None
        stack.enter_context(patch.object(host,'wide_pixels',lambda w,r:(np.uint8(st.p.closures),np.float32(.1))))
        stack.enter_context(patch.object(host.packet,'sensor_arrays',lambda *args:(np.array([st.p.closures],np.uint8),)))
        stack.enter_context(patch.object(host.packet,'packet',lambda role,arrays:arrays))
        stack.enter_context(patch.object(legacy.runner.base.Station,'withdrawal',
                                         lambda st,q:self.withdrawals.append(st.p.closures)))
        self.fix = legacy.LockedAdvanceFsmBehaviorTests()

    def capture(self,sensor,stamp,role):
        return (None,None),dict(sensor=sensor,stamp=stamp,serial=self.st.p.closures+1)

    def read(self,arrays):
        i = self.st.p.closures
        call = example(i)['call']
        obs = call['result']
        obs['digest'] = optics.fingerprint(arrays)
        self.change(i,obs)
        return call

    def sample(self,state,ref,closed,recovery,tag,prior_mm=None):
        st = self.st
        w = st.w
        w.steps(1)
        tick,epoch = w.ticks,st.epoch
        if state == 'HOLD':
            stage = dict(row0=[.1,.2,.3],entrance=[.1,.2,.295],direction=AXIS.tolist(),opening=HINGE.tolist())
            return self.fix.row('HOLD','in_band',tag,tick,epoch,staging=stage,reference=ref)
        assert state == 'WORK'
        i = st.p.closures
        row = self.fix.work_row(tag,tick,epoch,AXIS,HINGE,certified=prior_mm is not None)
        if tag == 'work_entrance':
            row['tool']['jaw'] = [0.,1.,0.]
        if prior_mm is not None:
            row.update(chart_anchor_mm=prior_mm,closed=closed)
        row.update(mm=STEPS[i],uncut=i == 0)
        if tag in ('entrance_work_ref','closed_secondary'):
            st.closed_work_count += 1
            st.review_work = dict(example(i)['work'],index=st.closed_work_count,tick=tick,joints=st.joints())
        return row

    def run(self):
        st = self.st
        def camera(q,*args):
            st.w.mode = 'READ' if np.array_equal(q,fsm.REVIEW) else 'WORK'
            st.moved()
            st.w.steps(1)
        def grip(opened):
            st.p.is_closed = not opened
            if not opened:
                st.p.closures += 1
        def event(kind,**v):
            if kind == 'review':
                st.event(kind,**v)
        def solve(xyz,*args):
            self.moves.append(float(xyz[2]))
            return st.ready
        noop = lambda *args:None
        io = fsm.IO(self.sample,st.token,st.joints,solve,lambda x:st.ready+.001,
                    noop,camera,grip,noop,noop,noop,noop,noop,(),
                    dict(transverse_x=[1.,0.,0.],transverse_y=[0.,1.,0.],axis_home=[0.,0.,1.],
                         rcm_world=[0.,0.,0.]),event)
        run,bound = self.host.bind(io)
        run(bound)


class AdapterTests(unittest.TestCase):
    def test_known_pilot_refusals_are_preserved(self):
        directory = host.ARCHIVE/'phase4_dual_review_v1'
        raw = (directory/'summary.json').read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),'e164df80bbbc26ba7dcc0d200f9d434ce83a61be3d39b8121d0fb444f2d86aa2')
        summary = json.loads(raw)
        start = (directory/'start.json').read_bytes()
        self.assertEqual(summary['start'],sha256(start).hexdigest())
        plan = json.loads(start)
        self.assertEqual(list(summary['rows']),list(plan['pairs']))
        self.assertEqual(len(plan['pairs']),4)
        for name,pin in plan['sources'].items():
            self.assertEqual(sha256((ROOT/name).read_bytes()).hexdigest(),pin,name)
        for name,item in summary['rows'].items():
            images = plan['pairs'][name]
            for k in ('stamp','cam_R','cam_t'):
                self.assertEqual(images['001_review'][k],images['wide/000_review'][k])
            self.assertTrue(item['work_measured'] and item['narrow_bound'])
            self.assertEqual((item['narrow'],item['wide'],item['wide_reason']),('UNCUT','UNKNOWN','no_aperture'))
            self.assertFalse(item['passed'] or item['committed'])
            self.assertEqual(item['veto'],'missing intact reference')
        self.assertFalse(summary['passed'] or summary['online'] or summary['motion_authority'] or summary['new_families'])

    def test_direct_wide_orientation_noise_mask_and_restoration(self):
        color = np.zeros((960,1280,3),np.uint8)
        color[0,0] = [7,8,9]
        depth = np.full((960,1280),.12,np.float32)
        depth[0,:4] = [0.,.30,float('nan'),float('inf')]
        res = [640,480]
        sim = SimpleNamespace(visionfloatparam_perspective_angle=1,
                              getVisionSensorRes=lambda cam:res.copy(),
                              setIntArray2Property=lambda cam,key,val:res.__setitem__(slice(None),val),
                              getObjectFloatParam=lambda cam,key:np.deg2rad(70),
                              handleVisionSensor=lambda cam:None,
                              getVisionSensorImg=lambda cam:(color.tobytes(),res.copy()),
                              getVisionSensorDepth=lambda cam,mode:(depth.tobytes(),res.copy()))
        w = SimpleNamespace(sim=sim,cam=2)
        rgb,z = host.wide_pixels(w,np.random.default_rng(10))
        self.assertEqual(res,[640,480])
        self.assertEqual(rgb[-1,0].tolist(),[7,8,9])
        np.testing.assert_array_equal(z[-1,:4],np.zeros(4))
        self.assertTrue(np.isfinite(z).all())
        self.assertAlmostEqual(float(np.std(z[:-1])),.0005,delta=2.e-6)
        sim.getVisionSensorDepth = lambda cam,mode:(b'',[640,480])
        with self.assertRaises(fsm.Stop):
            host.wide_pixels(w,np.random.default_rng(11))
        self.assertEqual(res,[640,480])

    def test_original_controller_and_station_events(self):
        with ExitStack() as stack:
            h = Harness(stack)
            h.run()
            self.assertEqual(h.st.pipe.commits,[True])
            self.assertEqual(h.withdrawals,[4])
            self.assertEqual(len(h.st._accepted_reviews),5)
            np.testing.assert_allclose(h.moves[1::2],[.003,.002,.002,.001953])
            self.assertIs(fsm.main.__globals__['advance_amount'],fsm.advance_amount)
            with self.assertRaises(fsm.Stop):
                h.host.withdrawal(h.st.ready)
            self.assertEqual(h.withdrawals,[4])

    def test_interrupted_first_pair_does_not_commit_reference(self):
        for cause in ('drift','tick','wide','narrow','marker','work'):
            with self.subTest(cause=cause),ExitStack() as stack:
                h = Harness(stack)
                def change(i,obs):
                    if cause == 'drift':
                        h.st.w.support_q['psm3'][0] += 1.e-9
                    if cause == 'tick':
                        h.st.w.steps(1)
                    if cause == 'marker':
                        h.st.w.sim.getObjectSpecialProperty = lambda _:1
                    if cause == 'work':
                        h.st.review_work['mm'] = .02
                    if cause == 'narrow':
                        obs['bound'] = False
                h.change = change
                if cause == 'wide':
                    h.st.pipe.script[0]['action'] = 'UNKNOWN'
                with self.assertRaises(fsm.Stop):
                    h.run()
                self.assertEqual((h.st.pipe.commits,h.moves,h.withdrawals),([False],[],[]))
                self.assertIsNone(h.st.last)
                self.assertEqual(h.host.gate.phase,'stopped')

    def test_expired_target_or_missing_original_approval_blocks_withdrawal(self):
        for cause in ('drift','event','work','row','tick'):
            with self.subTest(cause=cause),ExitStack() as stack:
                h = Harness(stack)
                event = h.st.event
                def invalidate(kind,**args):
                    event(kind,**args)
                    if args.get('status') == 'TARGET_CERT':
                        if cause == 'drift':
                            h.st.w.support_q['psm1'][0] += 1.e-9
                        if cause == 'event':
                            h.st._accepted_reviews.clear()
                        if cause == 'work':
                            h.st.review_work['mm'] -= .01
                        if cause == 'row':
                            h.st.last['interval_mm'][0] += .01
                        if cause == 'tick':
                            h.st.w.steps(1)
                h.st.event = invalidate
                with self.assertRaises((fsm.Stop,legacy.runner.drv.MotionVeto)):
                    h.run()
                self.assertEqual(h.withdrawals,[])
                self.assertEqual(h.host.gate.phase,'stopped')

    def test_partial_stops_original_loop_before_another_closure_or_withdrawal(self):
        with ExitStack() as stack:
            h = Harness(stack)
            def partial(i,obs):
                if i == 4:
                    obs.update(wall='PARTIAL',prefix=8)
                    obs.update(optics.decide(obs,CFG))
            h.change = partial
            with self.assertRaises(fsm.Stop):
                h.run()
            self.assertEqual((h.st.p.closures,len(h.st._accepted_reviews),h.withdrawals),(4,4,[]))
            self.assertFalse(h.host.log[-1]['accepted'])


if __name__ == '__main__':
    unittest.main()
