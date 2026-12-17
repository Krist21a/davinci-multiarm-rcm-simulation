"""Add one fresh optical comparison for missing support without changing the initial width."""
from unittest.mock import patch

import phase4_second_bite_session as prior
import phase4_hold_adjacent as bridge
from phase4_second_bite_session import MODE,ORDER,script,seal,session,control,live,check,World,Reader


class History:
    def __init__(self):
        self.frames = {}

    def measure(self,ask,reference,arrays):
        index = len(self.frames)
        check(index<len(ORDER) and (index==0)==(reference is None),'wrong support history')
        tag = ORDER[index]
        earlier = bridge.REFERENCES.get(tag)
        check(earlier is None or earlier in self.frames,'missing support reference')
        anchor,current,event = bridge.read(ask,reference,self.frames.get(earlier),arrays,earlier is not None)
        self.frames[tag] = current
        return anchor,event


class Trial(prior.Trial):
    def handoff(self,data):
        self.history = History()
        super().handoff(data)

    def verify_hold(self,tag,row,arrays):
        check(tag==ORDER[len(self.history.frames)],'out-of-order supporting image')
        with patch.object(live,'measurement',self.history.measure):
            super().verify_hold(tag,row,arrays)


def worker(out,lua,port,jobs):
    with patch.object(prior,'Trial',Trial):
        return prior.worker(out,lua,port,jobs)
