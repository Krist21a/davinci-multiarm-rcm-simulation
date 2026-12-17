"""Follow the registered bilateral waypoints with the original 0.05 mm preload increment."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import math

import phase4_relax_session as original
from phase4_relax_session import check,drive,fixture,World,s,script,seal,MODE,conditions,native,optical

INCREMENT = .00005


def increments(step):
    check(optical.number(step) and (step==-.0003 or 0.<step<=.00015),'wrong waypoint')
    n = 6 if step<0. else math.ceil(step/INCREMENT)
    return (step/n,)*n


class Ramp(drive.Ramp):
    """The camera sequence counts accepted commands, the actuator counts physical substeps."""
    def __init__(self,trial,snapshot,send):
        super().__init__(trial,snapshot,send)
        self.trial = trial
        self.motor = drive.Ramp(trial,trial.physical,send)
        trial.data['recovery']['increments'] = self.motor.events

    def _pair(self,step,instant):
        valid,self.failed = not self.failed,True
        check(valid and self.snapshot()==instant and self.trial.commands*2==len(self.events),
              'expired support request')
        index = len(self.motor.events)
        target = self.total+step
        rows = [dict(kind=arm,step_m=step,closures=2,closed=True,accepted=False,readback=False,
                     start=instant.tick,first=index) for arm in drive.ARMS]
        self.events.extend(rows)
        for delta in increments(step):
            physical = self.trial.physical()
            check(replace(physical,epoch=instant.epoch)==self.snapshot(),'stale actuator instant')
            self.motor._pair(delta,physical)
        end = self.trial.physical()
        proof = drive.readback(self.initial,self.u,target,drive.frames(self.w))
        check(not self.motor.failed and abs(self.motor.total-target)<1.e-12
              and end.tick==instant.tick+2*len(increments(step)),'unverified support waypoint')
        for j,row in enumerate(rows):
            row.update(end=end.tick,last=len(self.motor.events),accepted=True,readback=True,
                       net_mm=proof['displacement_mm'][j],residual_mm=proof['distance_mm'][j])
        self.trial.commands += 1
        self.failed = False
        self.total = target
        return self.snapshot()


class Trial(original.Trial):
    commands = 0

    def physical(self):
        return super().snapshot()

    def snapshot(self):
        return replace(self.physical(),epoch=self.commands)

    def challenge(self):
        with patch.object(original,'drive',SimpleNamespace(Ramp=Ramp,ARMS=drive.ARMS)):
            return super().challenge()


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
