"""Isolated bilateral travel at a closed second return. No permission to cut or release."""
import numpy as np

import phase4_challenge_fixture as fixture
from phase4_recovery_hold import Instant,number,require
from run_bilateral_tension_v1 import joint_solution,grip

ARMS = fixture.SIDES


def frames(w):
    return np.stack([grip.matrix(w,a+'_tcp') for a in ARMS])


def targets(initial,u,travel):
    """Preserve the actual, possibly reseated, grasp and each individual tool attitude."""
    origin = np.asarray(initial,float)
    axis = np.asarray(u,float)
    require(origin.shape==(2,3,4) and axis.shape==(3,) and np.isfinite(origin).all()
            and abs(np.linalg.norm(axis)-1.)<1.e-8 and number(travel) and abs(travel)<=.0015+1.e-15,
            'bad support coordinates')
    rotation = origin[:,:,:3]
    require(np.allclose(rotation.transpose(0,2,1)@rotation,np.eye(3),rtol=0.,atol=1.e-6)
            and (np.linalg.det(rotation)>0.).all()
            and (origin[1,:,3]-origin[0,:,3])@axis>0.,'wrong support order or basis')
    return origin[:,:,3]+np.array([[-1.],[1.]])*travel*axis


def readback(initial,u,travel,actual):
    """Evaluate both TCPs against one fixed origin so tracking errors cannot accumulate."""
    goal = targets(initial,u,travel)
    m = np.asarray(actual,float)
    require(m.shape==(2,3,4) and np.isfinite(m).all(),'invalid grasper pose')
    discrepancy = np.linalg.norm(m[:,:,3]-goal,axis=1)
    require((discrepancy<=1.e-5).all()
            and (np.sum(m[:,:,1:3]*np.asarray(initial)[:,:,1:3],axis=1)>.9999).all(),
            'support pose readback failed')
    return dict(distance_mm=(1000.*discrepancy).tolist(),
                displacement_mm=(1000.*((m[:,:,3]-np.asarray(initial)[:,:,3])@u)*[-1.,1.]).tolist())


def solve_pair(w,initial,u,travel):
    goal = targets(initial,u,travel)
    plans = {}
    for i,arm in enumerate(ARMS):
        q = joint_solution(w,arm,goal[i],initial[i,:,2],initial[i,:,1])
        require(q.shape==(6,) and np.isfinite(q).all(),'unreachable bilateral pose')
        plans[arm] = q.tolist()
    return plans


class Ramp:
    """The host owns guarded movement. Both solutions precede either write and any physics step."""
    def __init__(self,trial,snapshot,send):
        point = fixture.checkpoint(trial.data)
        self.w,self.snapshot,self.send = trial.w,snapshot,send
        self.start = snapshot()
        require(self.start.tick==point['steps'] and self.start.stamp==point['stamp']
                and self.start.parked is self.start.closed is True and self.start.closures==2,
                'not at the verified second return')
        self.initial = frames(self.w)
        self.u = np.array(self.w.u,copy=True)
        self.total = self.recovered = 0.
        self.events = []
        self.failed = self.injected = False
        readback(self.initial,self.u,0.,self.initial)

    def relax(self,condition):
        require(not self.injected and not self.events and not self.failed and self.snapshot()==self.start
                and fixture.recipe(condition)==fixture.RAMP,'invalid relaxation fixture')
        self.injected = True
        for i in range(0,len(fixture.RAMP),2):
            (left,step),(right,other) = fixture.RAMP[i:i+2]
            require((left,right)==ARMS and step==other,'invalid bilateral schedule')
            self._pair(step,self.snapshot())

    def recover(self,step,instant):
        require(number(step) and 0.<step<=.00015 and self.recovered+step<=.0015+1.e-15,
                'active travel exceeded')
        result = self._pair(step,instant)
        self.recovered += step
        return result

    def _pair(self,step,instant):
        valid,self.failed = not self.failed,True
        require(valid and self.snapshot()==instant and instant.closed is instant.parked is True
                and instant.closures==2 and instant.sensor==self.start.sensor,'expired bilateral pose')
        before = frames(self.w)
        readback(self.initial,self.u,self.total,before)
        travel = self.total+step
        q = solve_pair(self.w,self.initial,self.u,travel)
        require(self.snapshot()==instant and np.array_equal(frames(self.w),before),'changed during solve')
        records = []
        for a in ARMS:
            row = dict(kind=a,step_m=step,closures=instant.closures,closed=instant.closed,
                       accepted=False,readback=False,start=instant.tick,q=q[a])
            records.append(row)
            self.events.append(row)
            require(self.send(a,q[a],instant) is True and self.snapshot()==instant,'support command refused')
            row['accepted'] = True
        readback(self.initial,self.u,travel,frames(self.w))
        self.w.steps(2)
        end = self.snapshot()
        require(type(end) is Instant and end.closed is end.parked is True and end.closures==2
                and end.sensor==instant.sensor and end.epoch==instant.epoch+1 and end.tick==instant.tick+2
                and abs(end.stamp-instant.stamp-.1)<1.e-7,'unconfirmed support step')
        proof = readback(self.initial,self.u,travel,frames(self.w))
        for i,row in enumerate(records):
            row.update(end=end.tick,readback=True,net_mm=proof['displacement_mm'][i],
                       residual_mm=proof['distance_mm'][i])
        self.failed = False
        self.total = travel
        return end
