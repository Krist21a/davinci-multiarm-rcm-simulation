"""Repeat the passive pair with the deployed late chart and live closure counter."""
from unittest.mock import patch

import phase4_still_pair as first_pair
from phase4_still_pair import (World,s,first,chain,check,TIMES,KEYS,double,eye,active,origin_frames,
                               optical,repeat)


class Trial(first_pair.Trial):
    def inspect(self,i,model):
        # Match the late chart used by phase4_chain_visible.Trial.observe_chain.
        with patch.object(self,'chart_eye',self.late_eye):
            super().inspect(i,model)

    def calibrate(self):
        w,d = self.w,self.data
        cycle = d['cycles']['2']
        check(self.ensure(2,31,3,2)==cycle['actions'][-1]['after'] and w.position==17 and w.ticket is None
              and self.open_interlock.veto.phase=='advance' and self.port.closed()
              and not w.locked and not w.next_arm and len(self.raw)==TIMES[0],'not at closed stage')
        # Terminate the motion controller before any diagnostic use of a refused observation.
        self.open_interlock.veto.phase = 'stopped'
        self.phase('closed_stage_review')
        log = d['still'] = dict(views={},epoch=w.epoch,complete=False,authority=False)
        model,limits,_ = first.reach.constants()
        self.inspect(0,model)
        w.locked = True
        w.steps(1)
        w.locked = False
        self.next_frame()
        self.inspect(1,model)
        log['pair'] = double(log['views'])
        before = self.ensure(2,32,4,2)
        try:
            log['preparation'] = chain.prepare(d,2,self.batch['station'],model,limits)
        except ValueError as exc:
            log['geometry_error'] = str(exc)
        # The final log count is populated only on exit from first_bite.handoff.
        check(self.ensure(2,32,4,2)==before and self.open_interlock.veto.phase=='stopped'
              and 'reserve' not in cycle and not w.next_arm and w.position==17 and len(self.raw)==516
              and self.port.closures==2 and self.port.closed() and 'third_open' not in d,'unexpected motion')
        log['complete'] = True
