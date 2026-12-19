"""Third park. Reversible support trial behind the existing closed cutter interlock."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

import phase4_return_reader as eye
import phase4_third_crossover as wide
from phase4_third_crossover import fixture,s,check
from phase4_third_fixture import (drive,ARMS,START,END,KEY,ORDERS,capture,targets,feedback,distances)

MID = KEY+'_middle'
FIELD = MID+'_wide'
PARK = 'third_park'
ORIGIN = 'second_park'


def optical(loaded,xyz,frames):
    check(len(frames)==5,'wrong number of views')
    data = {k:np.array(loaded[k],float) for k in eye.META[:-1]}
    data['xyz'] = np.asarray(xyz,float)[:,0]
    for i,frame in enumerate(frames):
        for k,v in zip(eye.FIELDS,frame,strict=True):
            data[k+str(i)] = v
    buf = BytesIO()
    np.savez(buf,**data)
    answer = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                            input=buf.getvalue(),capture_output=True,timeout=120)
    check(answer.returncode==0,answer.stderr[-1000:].decode(errors='replace'))
    return json.loads(answer.stdout)


def keys(hd,field):
    return (ORIGIN,PARK,hd,wide.KEYS[0],field)


def assess(d,images,hd,field):
    a = d['observations']['arrival']
    loaded = a['call']['result']
    check(a['digest']==loaded['digest'] and loaded['observed'] and loaded['bound']
          and a['steps']==144 and d[ORIGIN]['steps']==353 and d[PARK]['steps']==START,
          'invalid optical history')
    xyz = d['hold']['arrival']['reply']['facts']['xyz']
    names = keys(hd,field)
    result = optical(loaded,xyz,[images[k] for k in names])
    check(result['images']==[d[k]['digest'] for k in names],'unbound optical response')
    return result


def route(travel,proposal):
    """A proposal may only undo completed outward travel. Veto the entire pair on conflict."""
    check(len(proposal)==2 and all(type(x) is bool for x in proposal) and
          any(travel==distances(o,3) for o in ORDERS),'invalid reversal request')
    if not any(proposal):
        return 'stay'
    if any((v>0.)!=q for v,q in zip(travel,proposal,strict=True)):
        return 'veto'
    return 'reverse'


class Trial(wide.Trial):
    def exposure(self,key,serial):
        w,d = self.w,self.data
        at = self.snapshot()
        check((key,serial,at.tick) in ((MID,2,START+6),(KEY,1,END)) and not w.pending and
              w.fixture_command is None and key not in self.open_images and key not in d,'invalid exposure')
        started = perf_counter_ns()
        pose = s.arms(w)
        pixels,shot,proof = capture(w.sim,w.cam,at.stamp,serial,d['seed'])
        self.open_images[key] = pixels
        digest = s.live.source.sensor.optics.fingerprint(pixels)
        d[key] = dict(stamp=at.stamp,steps=at.tick,digest=digest,lens=proof,shutter=shot,arms=pose,
                      capture_ms=(perf_counter_ns()-started)*1.e-6)
        check(self.snapshot()==at and s.arms(w)==pose and digest!=d[PARK]['digest'],'unstable HD exposure')

    def review_middle(self,travel):
        w,d = self.w,self.data
        started = perf_counter_ns()
        at = self.snapshot()
        pose = s.arms(w)
        self.exposure(MID,2)
        check(FIELD not in d and FIELD not in self.open_images and at.tick==START+6,'wrong review')
        pixels,row = wide.capture(w.sim,w.receiver.targets['wide'],d['fourth'],at.stamp,d['seed'],2)
        self.open_images[FIELD] = pixels
        d[FIELD] = dict(row,steps=at.tick,stamp=at.stamp,anchor=MID,paired=d[MID]['digest'],closures=3)
        result = assess(d,self.open_images,MID,FIELD)
        check(at==self.snapshot() and pose==s.arms(w) and not w.pending and w.fixture_command is None,
              'motion during review')
        action = route(travel,result['choice']['return_sides'])
        d['fixture']['review'] = dict(result=result,action=action,tick=at.tick,
            elapsed_ms=(perf_counter_ns()-started)*1.e-6)
        return action

    def calibrate(self):
        self.observe_fixture(0)
        w,d = self.w,self.data
        check(self.ensure(3,0,0,0)==d['fourth']['guards'][-1]['arms'] and len(self.raw)==START
              and self.open_interlock.veto.phase=='advance' and w.update==w.pending==0 and not w.locked,
              'not at verified third park')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = w.testing = True
        self.phase('closed_third_fixture')
        order = ORDERS[list(self.batch['cases']).index(w.args.challenge)]
        initial,u = drive.frames(w),np.array(w.u,copy=True)
        rec = d['fixture'] = dict(order=order,events=[],initial=initial.tolist(),axis=u.tolist(),
                                 complete=False,authority=False)
        action = None
        travel = distances(order,0)
        origin = s.arms(w)
        for j in range(6):
            a = self.snapshot()
            check(w.fixture_command is None and not w.pending and a.update==j,'unexpected update')
            if j==3:
                action = self.review_middle(travel)
            index = j+1 if j<3 else 5-j if action=='reverse' else 3
            old,travel = travel,distances(order,index)
            check(np.max(np.abs(np.subtract(travel,old)))<=fixture.STEP+1.e-15,'excessive step')
            before = drive.frames(w)
            feedback(initial,u,old,before)
            xyz = targets(initial,u,travel)
            pose = s.arms(w)
            q = [pose[arm]['q'] if travel[i]==old[i] else
                 drive.joint_solution(w,arm,xyz[i],initial[i,:,2],initial[i,:,1]).tolist()
                 if travel[i] else origin[arm]['q'] for i,arm in enumerate(ARMS)]
            check(self.snapshot()==a and s.arms(w)==pose and np.array_equal(drive.frames(w),before)
                  and np.shape(q)==(2,6) and np.isfinite(q).all(),'changed during solve')
            row = dict(start=a.tick,target_m=travel,before=pose,q=q,accepted=[],readback=False)
            rec['events'].append(row)
            w.fixture_command = q
            for i,arm in enumerate(ARMS):
                check(w.support(arm,q[i],a) and self.snapshot()==a,'fixture rejected')
                row['accepted'].append(arm)
            feedback(initial,u,travel,drive.frames(w))
            w.steps(2)
            b = self.snapshot()
            check(b.update==j+1 and b.tick==a.tick+2 and abs(b.stamp-a.stamp-.1)<1.e-7 and not w.pending,
                  'unfinished step')
            row.update(readback=True,after=s.arms(w),end=b.tick,
                       proof=feedback(initial,u,travel,drive.frames(w)))
        self.exposure(KEY,1)
        at = self.snapshot()
        self.sample('third_fixture_closed',True)
        check(self.snapshot()==at,'continued motion')
        rec.update(complete=True)
        self.observe_fixture(1)
