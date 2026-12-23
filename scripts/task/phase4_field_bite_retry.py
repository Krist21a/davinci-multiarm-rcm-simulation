"""Dispatch each of the four arrival frames to the reader for that physical pose."""
from unittest.mock import patch

import phase4_field_bite as original
from phase4_field_bite import stage,old,check,World,STEPS,BASE,chain,progress,reserve,NOISE


class ArrivalRoute(stage.Trial):
    def acquire_near(self,worker,at,obstacle,i):
        check(type(i) is int and i in range(4),'invalid arrival index')
        placed = self.data['placement']
        before = i<2
        check(len(placed['witnesses'])==i and (placed['action'] is None)==before
              and self.w.position==(16 if before else 17) and self.w.receiver.sequence==20+i
              and len(self.raw)==stage.TIMES[i],'arrival at wrong pose')
        capture = old.Trial.acquire_near if before else stage.Trial.acquire_near
        return capture(self,worker,at,obstacle,i)


class Trial(original.Trial,ArrivalRoute):
    # Both calls in the frozen controller (super and self) now reach the checked dispatcher.
    pass


def verify_dispatch():
    from types import SimpleNamespace
    calls = []
    def route(tag):
        def record(trial,worker,at,obstacle,i):
            calls.append((tag,i))
        return record
    with (patch.object(old.Trial,'acquire_near',route('approach')),
          patch.object(stage.Trial,'acquire_near',route('placement'))):
        for i,t in enumerate(stage.TIMES):
            trial = object.__new__(Trial)
            trial.data = dict(placement=dict(witnesses=list(stage.WITNESSES[:i]),action=None if i<2 else {}))
            trial.raw = range(t)
            trial.w = SimpleNamespace(position=16+int(i>=2),receiver=SimpleNamespace(sequence=20+i))
            reader = super(original.Trial,trial) if i<2 else trial
            reader.acquire_near(None,None,None,i)
    check(calls==[('approach',0),('approach',1),('placement',2),('placement',3)],'wrong image dispatch')
    return calls
