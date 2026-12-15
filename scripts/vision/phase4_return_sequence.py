"""Offline sequence validation of the extra WORK shutter following a camera return."""
from phase4_work_sequence import Sequence,packet


class ReturnSequence(Sequence):
    """Only a progress count crosses the return, never a previous target or displacement."""
    def reset(self):
        super().reset()
        self.returned = None

    def read(self,role,stamp,arrays):
        packet.check(not self.stopped)
        if self.previous!='review':
            if role=='return' or self.returned is not None:
                self.stopped = True
                raise packet.InvalidExposure('unexpected return view')
            return super().read(role,stamp,arrays)
        if self.returned is not None:
            if role!='work':
                self.stopped = True
                raise packet.InvalidExposure('expected pre-opening measurement')
            call = super().read(role,stamp,arrays)
            self.stopped = True
            packet.check(call['bound'] and call['agreement']
                         and call['observation']['landmark']['prefix']==self.returned)
            self.returned = None
            self.stopped = False
            return call
        self.stopped = True
        packet.check(role=='return')
        call = self.session.read('work',stamp,arrays)
        call.update(agreement=False,matched_return=False)
        if not call['bound']:
            return call
        obs = call['observation']
        packet.check(obs['digest'] not in self.seen and obs['jaw']=='closed' and obs['mode']=='measured')
        mark = obs['landmark']
        packet.check(mark is not None and not mark['cross_checked'] and type(mark['prefix']) is int
                     and mark['prefix']==self.parked==self.reviewed)
        self.seen.add(obs['digest'])
        self.returned = mark['prefix']
        call['matched_return'] = True
        self.stopped = False
        return call
