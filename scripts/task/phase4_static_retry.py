"""Fresh paired observations at a stationary closed cutter, with a fixed external fixture."""
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_recovered_stage as previous
from phase4_recovered_stage import (s,fixture,adjacent,active,check,World,START,TIMES,read_wide,origin_frames)
import phase4_static_review as eye
import phase4_occluded_support as detector

ORDERS = ('right_out','right_in')
SIGNS = ((0,1),(0,-1))
OFFSETS = (71000,72000)


def extra_names(i):
    check(type(i) is int and 0<=i<3,'unregistered exposure')
    return [('retry_'+str(i)+'_'+str(k),'retry_wide_'+str(i)+'_'+str(k)) for k in range(2)]


def measure(ask,reference,prior,frames,initial,loaded,origins,current,radii):
    _,_,event = detector.read(ask,reference,prior,current[0],True)
    info = eye.original(event)
    _,shot = adjacent.PRIMARY(ask,None,current[0])
    check(shot['ids']==[info['ids'][1]]*2 and loaded['facts']==event['reply']['facts'],
          'changed HD measurement')
    report = eye.observer.measure(active.read_pair,initial,loaded,frames,origins,current,shot['reply'],radii)
    peaks = eye.peak.observe(origins['restart'][1],current[1],np.array(initial['u'],float))
    return dict(optical=report,peaks=peaks,reading=eye.evidence(report,peaks,info,radii),
                direct=shot['reply'],event=event)


class Trial(previous.Trial):
    def calibrate(self):
        with patch.multiple(fixture,START=START,END=TIMES[-1],TICKS=TIMES,ORDERS=ORDERS,SIGNS=SIGNS):
            fixture.Trial.calibrate(self)

    def view_at(self,i):
        with patch.object(fixture,'wide',SimpleNamespace(capture=read_wide)):
            fixture.Trial.view_at(self,i)
        w,d = self.w,self.data
        pose = s.arms(w)
        before = self.snapshot()
        hd,aux = fixture.HD[i],fixture.WIDE[i]
        radii = self.batch['binding']['dual_confirmation']['radii']
        origins = origin_frames(d,self.open_images)
        def stable():
            check(before==self.snapshot() and pose==s.arms(w) and w.locked and not w.pending
                  and self.open_interlock.veto.phase=='stopped','moved during passive review')
        def collect(tag,key):
            stable()
            start = perf_counter_ns()
            q = measure(self.ask_hold,self.reference,self.history.frames['third_confirm'],self.loaded_work,
                d['observations']['arrival']['call']['result'],d['hold']['arrival']['reply'],origins,
                [self.open_images[tag],self.open_images[key]],radii)
            check([q['reading'][z] for z in ('hd','wide')]==[d[tag]['digest'],d[key]['digest']],
                  'unbound read')
            stable()
            return dict(q,ms=(perf_counter_ns()-start)*1.e-6)
        record = d.setdefault('static_retry',{})[hd] = dict(tick=before.tick,initial=collect(hd,aux),fresh=[])
        for (tag,key),offset in zip(extra_names(i),OFFSETS,strict=True):
            check(all(k not in d and k not in self.open_images for k in (tag,key)),'repeated shutter')
            seed = d['seed']+offset
            stamp = before.stamp
            start = perf_counter_ns()
            pixels,shot,lens = fixture.capture(w.sim,w.cam,stamp,i+6,seed)
            self.open_images[tag] = pixels
            d[tag] = dict(stamp=stamp,steps=before.tick,digest=s.live.source.sensor.optics.fingerprint(pixels),
                          shutter=shot,lens=lens,arms=pose,capture_ms=(perf_counter_ns()-start)*1.e-6)
            stable()
            frames,proof = read_wide(w.sim,w.receiver.targets['wide'],d['third'],stamp,seed,i)
            self.open_images[key] = frames
            d[key] = dict(proof,steps=before.tick,stamp=stamp,anchor=tag,paired=d[tag]['digest'],closures=2)
            record['fresh'].append(collect(tag,key))
        record['assessment'] = eye.compare(record['initial']['reading'],[x['reading'] for x in record['fresh']])
        stable()
        print('static retry',hd,before.tick,'three synchronous pairs',flush=True)
