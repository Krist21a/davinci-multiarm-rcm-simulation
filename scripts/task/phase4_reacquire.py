"""Closed-cutter imaging under a registered replay of earlier optical distances, P1 only."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

import phase4_uneven_views as fixture
from phase4_uneven_views import bridge,camera,drive,readback,check
import phase4_right_lead as paired

TICKS = (483,484,499,500,515,516)
MODE = 'independent'


def steps(plan):
    """Same 33 paired transactions as the sealed optical hypothesis. No material input."""
    check(plan['authority'] is False and len(plan['mm'])==2 and
          all(type(x) in (float,int) and .55<x<=1.5 for x in plan['mm']),'invalid displacement')
    first = tuple(float(x)/30./1000. for x in plan['mm'])
    last = tuple((.2*float(x)-r)/9./1000. for x,r in zip(plan['mm'],(0.,.10),strict=True))
    sequence = [first]*24+[last]*9
    check(all(0.<v<=.00005 for row in sequence for v in row) and
          np.allclose(np.sum(sequence,axis=0)*1000.,plan['moves'][MODE],rtol=0.,atol=1.e-12) and
          max(plan['moves'][MODE])<=1.5,'changed dose or increment')
    return list(zip((*range(415,463,2),*range(464,482,2)),sequence,strict=True))


class Trial(fixture.Trial):
    def restored_view(self,j):
        w,d = self.w,self.data
        rec = d['recovery']
        key = 'recovery_'+str(j)
        at = self.physical()
        arms = bridge.arms(w)
        check(2<=j<8 and j==len(rec['observed']) and at.tick==TICKS[j-2] and at.epoch==63
              and w.next_arm==0 and key not in d and key not in self.open_images and
              (j==2 or arms==d['recovery_2']['arms']),'stale or moving exposure')
        pixels,shot,lens = bridge.capture(w.sim,w.cam,at.stamp,j+1,d['seed'])
        self.open_images[key] = pixels
        d[key] = dict(before=asdict(at),after=asdict(self.physical()),stamp=at.stamp,steps=at.tick,
                      arms=arms,digest=camera.optics.fingerprint(pixels),lens=lens,shutter=shot,
                      q=arms['psm2']['q'],jaws=arms['psm2']['joints'],main_serial=w.receiver.sequence)
        rec['observed'].append(key)
        if j<=3:
            self.capture_wide(j+1,key)
        check(self.physical()==at and bridge.arms(w)==arms and not self.auxiliary.failed,
              'changed during observation')
        print('stationary',key,at.tick,flush=True)

    def reproduce(self,record):
        w,d = self.w,self.data
        rec = d['recovery']
        origin = self.physical()
        digests = [d['observations']['arrival']['digest'],d['second_park']['digest'],d['split_wide_0']['digest']]
        for i in range(2):
            digests.extend((d['recovery_'+str(i)]['digest'],d['split_wide_'+str(i+1)]['digest']))
        check(digests==record['images'] and len(set(digests))==7 and origin.tick==415 and
              origin.epoch==30 and d['recovery_0']['arms']==d['recovery_1']['arms']==bridge.arms(w)
              and len(self.auxiliary.seen)==3,'different optical history')
        initial = drive.frames(w)
        motion = SimpleNamespace(failed=False,snapshot=self.physical,send=w.support,start=origin,
                                 w=w,initial=initial,u=np.array(w.u,copy=True),events=[])
        row = rec['playback'] = dict(initial=initial.tolist(),images=digests,events=motion.events)
        travel = (0.,0.)
        for i,(tick,pair) in enumerate(steps(record['plan'])):
            if i==24:
                w.steps(1)
            now = self.physical()
            check(now.tick==tick and now.epoch==30+i and w.next_arm==0,'unexpected fixture time')
            travel = paired.transaction(motion,travel,pair,now)
            check(not motion.failed and w.next_arm==0 and len(motion.events)==2*i+2,'partial fixture')
        check(np.allclose(np.array(travel)*1000.,record['plan']['moves'][MODE],rtol=0.,atol=1.e-12) and
              self.physical().tick==482,'changed total dose')
        row['terminal'] = readback(initial,motion.u,travel,drive.frames(w))
        for j,t in enumerate(TICKS,2):
            for _ in range(t-self.physical().tick):
                w.steps(1)
            self.restored_view(j)
        check(len(self.auxiliary.seen)==5 and self.physical().tick==516 and
              self.physical().tick-353<=164 and self.physical().closures==2,'unexpected final state')
        readback(initial,motion.u,travel,drive.frames(w))

    def challenge(self):
        w,d = self.w,self.data
        point = bridge.fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        w.locked = True
        self.phase('support_rehearsal')
        levels = self.batch['binding']['uneven']['levels_um'][w.args.challenge]
        path = fixture.schedule(levels)
        initial,u = drive.frames(w),np.array(w.u,copy=True)
        rec = d['recovery'] = dict(checkpoint=point,levels_um=levels,initial=initial.tolist(),
                                   axis=u.tolist(),observed=[],events=[],complete=False)
        try:
            self.auxiliary = camera.Wide(w.sim,w.receiver.targets['wide'],self.fixed_view,d['seed'])
            self.capture_wide(0,'second_park')
            for i in range(30):
                self.change(initial,u,path,i)
            for j in range(2):
                self.stationary(j)
            readback(initial,u,path[-1],drive.frames(w))
            self.reproduce(self.batch['binding']['reacquire'][w.args.challenge])
            self.sample('visual_field',True)
            rec['complete'] = True
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch)
            self.open_interlock.veto.phase = 'stopped'
