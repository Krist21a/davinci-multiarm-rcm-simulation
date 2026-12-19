"""Reacquire all four histories with a shutter name distinct from the inherited extra log."""
from time import perf_counter_ns

import phase4_dual_confirmation as original
from phase4_dual_confirmation import (prior,bridge,check,wide,reader,match,read_pair,confirmed,key,LATE)


class Trial(prior.Trial):
    # The original hierarchy uses self.extra for the list of bilateral samples.
    take_confirmation_view = original.Trial.extra

    def expose_support(self,i,policy,measure):
        d,w = self.data,self.w
        log = d.setdefault('dual_evidence',{})
        hd,tag = 'recovery_'+str(i),key(i+1)
        check(len(log)==i and hd not in log,'stale confirmation sequence')
        start = perf_counter_ns()
        decision = None
        try:
            decision = super().expose_support(i,policy,measure)
        finally:
            if 'event' in d.get(hd,{}):
                at = self.fixed_view()
                pose = bridge.arms(w)
                if i+1>=len(prior.KEYS):
                    self.take_confirmation_view(tag,hd,i+1,lambda:(self.fixed_view(),bridge.arms(w)))
                check(d[tag]['paired_digest']==d[hd]['digest'] and d[tag]['hd']==hd
                      and at.tick==d[hd]['steps'] and at.stamp==d[hd]['stamp'],'missing co-timed image')
                view = read_pair(d['observations']['arrival']['call']['result'],d['hold']['arrival']['reply'],
                    [self.loaded_work,*(self.open_images[x] for x in ('second_park',key(0),hd,tag))],
                    self.batch['binding']['dual_confirmation']['radii'])
                check(at==self.fixed_view() and pose==bridge.arms(w) and
                      view['images'][1:]==[d[x]['digest'] for x in ('second_park',key(0),hd,tag)],
                      'unverified image sequence')
                log[hd] = dict(tick=at.tick,wide=tag,view=view,accepted=match(decision,view),
                               elapsed_ms=(perf_counter_ns()-start)*1.e-6)
        check(log[hd]['accepted'],'uncertain or conflicting dual view before motion')
        return decision

    def restart(self):
        confirmed(self.data)
        return super().restart()

    def observe_chain(self,n,i,model):
        # Only record images at the closed, stationary checks. They never change a refusal.
        try:
            return super().observe_chain(n,i,model)
        finally:
            hd = bridge.chain.tags(n)[i]
            if n in (2,3) and i in LATE and hd in self.open_images and hd in self.data:
                count = (1,1,2,2,3,4,8,8)[i]
                def fixed():
                    check(self.port.closed(),'open cutter at a stationary observation')
                    return self.ensure(n,bridge.chain.STEPS[i],i+1,count)
                self.take_confirmation_view('dual_'+hd,hd,10*n+i,fixed)
