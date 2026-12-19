"""Guarded unilateral excursion. Fixed motion schedule with passive optical checkpoints."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_shaft_return as reader
import phase4_side_probe as prior
from phase4_side_probe import (KEYS,ORDERS,ARMS,STEP,drive,s,native,World,script,seal,MODE,fixture,
                               check,camera,HOME,install,feedback,goals)

TICKS = (353,354,366,372,378)


def trajectory(order):
    check(tuple(order) in ORDERS,'invalid side')
    index = order[0]
    for n in (1,2,3,4,5,6,5,4,3,2,1,0):
        travel = [0.,0.]
        travel[index] = n*STEP
        yield index,travel


def optical(frames,u):
    data = dict(axis=np.asarray(u,float))
    for i,frame in enumerate(frames):
        for name,array in zip(('rgb','depth','valid'),frame,strict=True):
            data[f'{name}_{i}'] = array
    start = perf_counter_ns()
    buf = BytesIO()
    np.savez(buf,**data)
    reply = subprocess.run([sys.executable,'-I','-B',str(Path(reader.__file__).resolve())],
                           input=buf.getvalue(),capture_output=True,timeout=120)
    check(reply.returncode==0,reply.stderr[-1200:].decode(errors='replace'))
    return dict(json.loads(reply.stdout),process_ms=(perf_counter_ns()-start)*1.e-6)


class Trial(prior.Trial):
    def passive(self,i,a):
        d = self.data
        arrival = d['observations']['arrival']
        loaded = arrival['call']['result']
        check(loaded['observed'] and loaded['bound'] and loaded['digest']==arrival['digest']
              and arrival['steps']==144,'unbound optical axis')
        keys = KEYS[:i+1]
        out = optical([self.open_images[k] for k in keys],loaded['u'])
        ids = [r['digest'] for r in out['images']]
        check(ids==[d[k]['digest'] for k in keys] and len(out['assessments'])==i-1
              and self.field_state()==a,'changed passive checkpoint')
        d['field']['passive'].append(dict(tick=a.tick,digests=ids,anchor=arrival['digest'],
            assessments=out['assessments'],process_ms=out['process_ms']))

    def change(self,initial,u,old,travel,index):
        w,d = self.w,self.data
        a = self.snapshot()
        j = len(d['recovery']['events'])
        check(a.epoch==j and a.tick==354+2*j and w.next_arm==0 and w.receiver.sequence==20
              and 0<=j<12 and (index,travel)==list(trajectory(d['recovery']['order']))[j]
              and np.allclose(np.subtract(travel,old),np.eye(2)[index]*(STEP if j<6 else -STEP),
                              rtol=0.,atol=1.e-15),
              'unbound unilateral stimulus')
        before = drive.frames(w)
        feedback(initial,u,old,before)
        positions = goals(initial,u,travel)
        arms = s.arms(w)
        q = [arms[arm]['q'] for arm in ARMS]
        q[index] = drive.joint_solution(w,ARMS[index],positions[index],initial[index,:,2],
                                        initial[index,:,1]).tolist()
        check(np.shape(q)==(2,6) and np.isfinite(q).all() and self.snapshot()==a
              and s.arms(w)==arms and np.array_equal(drive.frames(w),before),'changed during solve')
        record = dict(start=a.tick,index=index,target_m=travel,q=q,accepted=[],readback=False)
        d['recovery']['events'].append(record)
        for i,arm in enumerate(ARMS):
            check(w.support(arm,q[i],a) is True and self.snapshot()==a,'native fixture rejected')
            record['accepted'].append(arm)
        feedback(initial,u,travel,drive.frames(w))
        w.steps(2)
        b = self.snapshot()
        check(b.epoch==a.epoch+1 and b.tick==a.tick+2 and b.sensor==a.sensor and w.next_arm==0
              and abs(b.stamp-a.stamp-.1)<1.e-7,'incomplete actuator step')
        proof = feedback(initial,u,travel,drive.frames(w))
        record.update(readback=True,end=b.tick,proof=proof)

    def challenge(self):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = True
        self.phase('support_rehearsal')
        order = ORDERS[list(self.batch['cases']).index(w.args.challenge)]
        field = d['field'] = dict(frames=[],passive=[],complete=False)
        rec = d['recovery'] = dict(checkpoint=point,order=list(order),complete=False,events=[])
        sensor = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        initial = drive.frames(w)
        u = np.array(w.u,copy=True)
        rec.update(initial=initial.tolist(),axis=u.tolist())
        travel = [0.,0.]
        feedback(initial,u,travel,initial)

        def expose(i):
            a = self.field_state()
            check(a.tick==TICKS[i] and w.epoch==(0,0,6,9,12)[i] and len(sensor.seen)==i,'mistimed image')
            self.observe_wide(sensor,KEYS[i])
            check(sensor.previous==a==self.field_state() and not sensor.failed,'changed during exposure')
            if i>=2:
                self.passive(i,a)
        try:
            expose(0)
            w.steps(1)
            expose(1)
            for j,(index,target) in enumerate(trajectory(order),1):
                self.change(initial,u,travel,target,index)
                travel = target
                if j in (6,9,12):
                    expose(j//3)
            w.steps(1)
            feedback(initial,u,travel,drive.frames(w))
            check(len(sensor.seen)==5 and field['frames']==list(KEYS) and w.epoch==12,'missing observation')
            self.sample('visual_field',True)
            rec['complete'] = field['complete'] = True
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch)


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
