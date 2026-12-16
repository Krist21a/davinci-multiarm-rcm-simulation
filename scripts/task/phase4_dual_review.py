"""Paired, stationary native ECM REVIEW for the simulation. No standalone motion entry point."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter_ns
from types import FunctionType

import numpy as np

from phase4_review_veto import Veto,check,fsm,number,optics
import phase4_camera_packet as packet
import phase4_projected_channel as projected
from stage2_world_b_capture import optics as marker_state

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT/'validation/task'
CALIBRATION = ARCHIVE/'phase4_projected_development_v1/calibration-summary.json'
PROOF = ARCHIVE/'phase4_projected_qualification_v3/reconciliation.json'
K = (1280,960,640/math.tan(math.radians(35)),.3)


def parameters():
    # Host setup only. The isolated optical worker receives no receipt, case, path or labels.
    proof = PROOF.read_bytes()
    payload = CALIBRATION.read_bytes()
    check(sha256(proof).hexdigest() == '88ab6acb85a8db77a59a6d365c3c5130913053ca05358ef5041bc7de2d5c4eb3'
          and json.loads(proof)['qualification'] is True and sha256(payload).hexdigest() ==
          '2a2e756cf07046efa81419b5f8bf56b39d9864c6ca82c24c3b9baf440f59c7cb','changed qualification or model')
    cfg = json.loads(payload)
    return cfg['models'],cfg['selection']


def guard(st,ref,tag):
    w = st.w
    st.p.guard()
    check(w.markers is False and w.args.printed is False and w.far == packet.FAR
          and set(w.green) == {'psm1','psm2','psm3'} and st.p.closed()
          and st._read_base_eligible(ref,tag,True),'review pose, jaws or marker state')
    for name,expected in w.green.items():
        check(expected['alias'] == name+'_tool_tip_visual','wrong marker alias')
        state = marker_state(w.sim,w.by[expected['alias']])
        check(state == expected['after'] and state[1] == 0
              and not state[0] & w.sim.objectspecialproperty_renderable,'visible tool marker')
    return st._physical_snapshot()


def wide_pixels(w,rng):
    """Keep the physical surface. Never synthesize texture or read the simulator mesh."""
    s,cam = w.sim,w.cam
    key = s.visionfloatparam_perspective_angle
    old = list(s.getVisionSensorRes(cam))
    angle = s.getObjectFloatParam(cam,key)
    size = list(K[:2])
    check(old == [640,480] and abs(angle-math.radians(70)) < 1.e-6,'wrong wide lens')
    try:
        s.setIntArray2Property(cam,'resolution',size)
        s.handleVisionSensor(cam)
        color,rs = s.getVisionSensorImg(cam)
        meters,ds = s.getVisionSensorDepth(cam,1)
        check(list(rs) == list(ds) == size,'wrong wide resolution')
    finally:
        s.setIntArray2Property(cam,'resolution',old)
    check(list(s.getVisionSensorRes(cam)) == old and abs(s.getObjectFloatParam(cam,key)-angle) < 1.e-6,
          'wide lens not restored')
    rgb = np.frombuffer(color,np.uint8).reshape(960,1280,3)[::-1].copy()
    z = np.frombuffer(meters,'<f4').reshape(960,1280)[::-1]
    depth = z+rng.standard_normal(z.shape,dtype=np.float32)*packet.SIGMA
    valid = np.isfinite(z) & (z > 0) & (z < packet.FAR-1.e-6) & (depth > 0) & (depth < packet.FAR)
    depth[~valid] = 0
    check(valid.any(),'missing wide depth')
    return rgb,depth


def wide_read(pipe,inputs,token,ref,pose):
    ready = perf_counter_ns()
    request = dict(state='READ',epoch=token[0],tick=token[1],reference=ref,
                   K=list(K),R=pose['R'].tolist(),t=pose['t'].tolist())
    check(pipe.request({'wake':True}) == {'awake':True},'wide wake refused')
    start = perf_counter_ns()
    pipe.image[:],pipe.depth[:] = inputs
    out = pipe.request(request)
    end = perf_counter_ns()
    check((out['epoch'],out['tick']) == token and out['state'] == 'READ','stale wide worker reply')
    return dict(out,wall_ms=(end-start)*1.e-6,observer_wall_ms=out['wall_ms'],
                ready_to_reply_ms=(end-ready)*1.e-6,wake_ms=(start-ready)*1.e-6,
                R=request['R'],t=request['t'],ecm=list(fsm.REVIEW),focal=K[2],
                attempt_at_pause=1,retry_cause=None,closed=True,reference=ref,
                tag='review_ref' if ref else 'review')


class ReviewHost:
    """Own the paired READ only. Preserve the original station's event and withdrawal checks."""
    def __init__(self,station,shutter,camera,gate,pool,wide_rng,narrow_rng):
        self.st,self.shutter,self.camera,self.gate = station,shutter,camera,gate
        self.pool,self.wide_rng,self.narrow_rng = pool,wide_rng,narrow_rng
        self.log = []
        self.terminal = None

    def capture(self,ref,closed,recovery,tag,prior_mm=None):
        st = self.st
        w = st.w
        started = perf_counter_ns()
        entry = dict(accepted=False)
        self.log.append(entry)
        pending = False
        try:
            check(self.gate.phase == 'review' and ref is (self.gate.last is None) and closed is True
                  and recovery is False and prior_mm is None and tag == ('review_ref' if ref else 'review'),
                  'invalid review request')
            before = guard(st,ref,tag)
            work = st._review_binding()
            check(work is not None and len(st.r['frames']) + 2*len(self.log) <= 128,'WORK or exposure budget')
            work_snapshot = st._freeze_readback(work)
            token,stamp = st.token(),w.sim.getSimulationTime()
            check(number(stamp) and stamp >= 0 and token[1] > st.last_tick,'old review shutter')
            st.last_tick = token[1]
            entry.update(token=token,stamp=stamp,closures=st.p.closures,work_tick=work['tick'])
            wide = wide_pixels(w,self.wide_rng)
            pending = ref
            row = wide_read(st.pipe,wide,token,ref,before)
            row.update(post_bite_mm=st._post_bite_scalar())
            entry.update(wide=row.copy(),wide_hash=optics.fingerprint(wide))
            check(st.token() == token and w.sim.getSimulationTime() == stamp
                  and st._same_physical(before,guard(st,ref,tag)),'motion between review lenses')
            raw,lens = self.shutter.capture(w.cam,stamp,'review')
            ready = perf_counter_ns()
            check(lens['stamp'] == stamp and lens['sensor'] == w.cam,'stale narrow shutter')
            arrays = packet.packet('review',packet.sensor_arrays('review',*raw,self.narrow_rng))
            fingerprint = self.pool.submit(optics.fingerprint,arrays)
            call = self.camera.read(arrays)
            narrow_hash = fingerprint.result()
            call['ready_ms'] = (perf_counter_ns()-ready)*1.e-6
            entry.update(narrow=call,narrow_hash=narrow_hash,serial=lens['serial'])
            after = guard(st,ref,tag)
            check(st._same_physical(before,after) and st.token() == token and w.sim.getSimulationTime() == stamp
                  and st._review_binding() is work and st._freeze_readback(work) == work_snapshot,
                  'motion or replaced WORK during review')
            reading = self.gate.reconcile(row,work,st._post_bite_scalar(),st.p.closures,token,
                                         entry['wide_hash'],narrow_hash,call)
            if ref:
                pending = False
                ack = st.pipe.request(dict(commit=True,tick=token[1],state='READ'))
                check(ack.get('committed') is True,'wide reference commit refused')
            check(st.token() == token and w.sim.getSimulationTime() == stamp,'expired paired review')
            if reading.status == 'TARGET_CERT':
                self.terminal = (deepcopy(row),after,stamp,work_snapshot)
            st.last = row
            entry.update(accepted=True,upper_mm=reading.upper)
            return row
        except Exception:
            self.gate.phase = 'stopped'
            st.last = None
            if pending:
                st.pipe.request(dict(commit=False,tick=token[1],state='READ'))
            raise
        finally:
            entry['total_ms'] = (perf_counter_ns()-started)*1.e-6

    def withdrawal(self,ready):
        self.gate.take('withdraw')
        st = self.st
        row,pose,stamp,work = self.terminal
        self.terminal = None
        check(st.fresh('READ') == row and st.token() == self.gate.last.token
              and st.p.closures == self.gate.last.closures and st._freeze_readback(st._review_binding()) == work
              and st._same_physical(pose,guard(st,False,'review')) and st.w.sim.getSimulationTime() == stamp,
              'expired terminal review')
        # Station requires its own accepted first-shot event and checks topology after return.
        st.withdrawal(ready)

    def bind(self,io):
        """Pair with native HOLD/WORK callbacks. No patch to the signed controller or global state."""
        check(io.sample != self.st.capture,'legacy surface renderer is not a native camera')
        def sample(state,*args,**kwargs):
            check(self.gate.phase not in ('withdraw','stopped'),'closed review sequence')
            if state == 'READ':
                return self.capture(*args,**kwargs)
            check(len(self.st.r['frames']) + 2*len(self.log) < 128,'exposure budget')
            return io.sample(state,*args,**kwargs)
        fn = fsm.main
        controller = FunctionType(fn.__code__,dict(fn.__globals__,advance_amount=self.gate.advance_amount),
                                  fn.__name__,fn.__defaults__,fn.__closure__)
        return controller,replace(io,sample=sample,withdrawal=self.withdrawal)


@contextmanager
def session(station,shutter,wide_rng,narrow_rng):
    check(wide_rng is not narrow_rng,'shared depth noise generator')
    models,selection = parameters()
    with projected.channel(models,selection) as reader,ThreadPoolExecutor(max_workers=1) as pool:
        reader.reset()
        yield ReviewHost(station,shutter,reader,Veto(models,selection),pool,wide_rng,narrow_rng)
