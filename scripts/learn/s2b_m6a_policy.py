"""Pure scalar controller for the simulation-only S2-B/M6a optical tension recovery."""
import math


def expected_action(e,mad):
    if mad>.15:
        return 'dispersion'
    if e>.12:
        return 'would_pull'
    if e<-.12:
        return 'overstretch_veto'
    return 'in_band'


class Policy:
    def __init__(self,epoch):
        self.epoch=epoch
        self.tick=-1
        self.updates=0
        self.travel=0.
        self.consecutive=0
        self.stopped=False

    def _fail(self):
        self.stopped=True
        return 'HOLD',()

    def consume(self,row,epoch,tick):
        if self.stopped:
            return 'HOLD',()
        e=row.get('e_out_mm') if type(row) is dict else None
        mad=row.get('MAD_out_mm') if type(row) is dict else None
        wall=row.get('wall_ms') if type(row) is dict else None
        action=row.get('action') if type(row) is dict else None
        valid=(type(row) is dict and type(epoch) is int and type(tick) is int and
               epoch==self.epoch and row.get('epoch')==epoch and row.get('tick')==tick and
               type(row.get('epoch')) is int and type(row.get('tick')) is int and tick>self.tick and
               type(e) in (int,float) and type(mad) in (int,float) and type(wall) in (int,float) and
               math.isfinite(e) and math.isfinite(mad) and math.isfinite(wall) and
               0<=mad<=.15 and 0<=wall<=200 and action==expected_action(float(e),float(mad)))
        if not valid:
            return self._fail()
        self.tick=tick
        e=float(e)
        if action=='in_band':
            self.consecutive+=1
            if self.consecutive>=2:
                self.stopped=True
                return 'COMPLETE',()
            return 'CONFIRM_SECOND_READ',()
        self.consecutive=0
        if action!='would_pull':
            return self._fail()
        if self.updates>=4:
            return self._fail()
        step=min(.001*1.5*e,.0006,max(0.,.0015-self.travel))
        if step<=0:
            return self._fail()
        n=math.ceil(step/.00015)
        each=step/n
        if n<1 or each<=0 or each>.00015+1e-15:
            return self._fail()
        self.updates+=1
        self.travel+=step
        return 'RECOVER_TENSION',(each,)*n

    def refuse(self):
        self.stopped=True
