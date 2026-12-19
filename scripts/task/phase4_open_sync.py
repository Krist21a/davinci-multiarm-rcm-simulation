"""Fixed, extra optical shutters only. All original requests and refusals remain binding."""
from time import perf_counter_ns

import numpy as np

import phase4_confirmed_rows as active
import phase4_support_resume as bridge
from phase4_confirmed_rows import check,source

TAGS = bridge.chain.tags(2)[:6]
TICKS = (499,500,515,516,519,534)
OFFSETS = (83000,84000)


def names(hd,j):
    check(hd in TAGS and j in (0,1),'unregistered repeat')
    key = 'sync_'+str(j)+'_'+hd
    return key,key+'_wide'


class Trial(active.Trial):
    def observe_chain(self,n,i,model):
        try:
            return super().observe_chain(n,i,model)
        finally:
            if n==2 and i<len(TAGS) and TAGS[i] in self.data and TAGS[i] in self.open_images:
                self.passive(i)

    def passive(self,i):
        hd = TAGS[i]
        d,w,p = self.data,self.w,self.port
        row = d[hd]
        tick,stamp = row['steps'],row['stamp']
        count = (1,1,2,2,3,4)[i]
        def fixed():
            pose = self.ensure(2,bridge.chain.STEPS[i],i+1,count)
            check(pose==d['cycles']['2']['actions'][-1]['after'] and w.ticket is None
                  and tick==TICKS[i]==len(self.raw) and stamp==w.sim.getSimulationTime()
                  and not w.locked and not w.markers and w.truth.strict and p.closures==2
                  and p.closed()==(i<4) and np.array_equal(p.q(),row['q'])
                  and np.array_equal(p.grip(),row['jaws']),'movement during passive capture')
            return pose
        pose = fixed()
        aux = 'dual_'+hd
        if i>=4:
            self.take_confirmation_view(aux,hd,20+i,fixed)
        check(d[aux]['hd']==hd and d[aux]['paired_digest']==row['digest']
              and d[aux]['steps']==tick and d[aux]['stamp']==stamp,'missing synchronized original')
        seen = {row['digest'],d[aux]['digest']}
        for j,offset in enumerate(OFFSETS):
            key,wide = names(hd,j)
            check(all(k not in self.open_images and k not in d for k in (key,wide)),'duplicate frame')
            seed = d['seed']+offset
            start = perf_counter_ns()
            pixels,shot,lens = bridge.capture(w.sim,w.cam,stamp,i+1,seed)
            digest = source.sensor.optics.fingerprint(pixels)
            check(fixed()==pose and digest not in seen,'stale extra HD')
            self.open_images[key] = pixels
            d[key] = dict(digest=digest,steps=tick,stamp=stamp,original=hd,authority=False,arms=pose,
                          shutter=shot,lens=lens,capture_ms=(perf_counter_ns()-start)*1.e-6)
            frames,proof = active.dual.wide.capture(w.sim,w.receiver.targets['wide'],d['third'],stamp,seed,20+i)
            check(fixed()==pose and proof['before']==d[aux]['before'] and
                  proof['digest'] not in seen|{digest},'stale extra wide')
            self.open_images[wide] = frames
            d[wide] = dict(proof,steps=tick,stamp=stamp,hd=key,paired_digest=digest,authority=False)
            seen.update((digest,proof['digest']))
        print('synchronized',hd,tick,len(seen),flush=True)
