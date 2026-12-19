"""Paired HD and wide observation in the unchanged unilateral rehearsal. No actuation by the reader."""
from dataclasses import asdict
from time import perf_counter_ns
from unittest.mock import patch

import phase4_side_crossover as prior
from phase4_side_crossover import (ORDERS,KEYS,TICKS,STEP,ARMS,drive,trajectory,feedback,optical,script,seal,
                                   HOME,MODE,s,native,World,check,install,reader)
import phase4_support_resume as bridge
import phase4_transverse_recovery as route
from phase4_recovery_hold import observed

HD_TICKS = (*TICKS[1:],383)
HD_KEYS = tuple('recovery_'+str(i) for i in range(5))


def propose(vision,event):
    """Observe only. In-band material never requests motion, even with an incomplete return."""
    current = event['reply']['current']
    m = current['measurement']
    side = vision['original']['side']
    state = vision['labels']['appearance']
    proposal = dict(suggestion='hold',side=None,state=state,action=m['action'])
    if m['action'] in ('missing','dispersion','overstretch_veto'):
        return proposal
    action,_,_ = observed(event)
    if state=='unresolved' or side not in reader.eye.SIDES:
        return proposal
    if action=='would_pull' and state in ('displaced','partial'):
        return dict(proposal,suggestion='consider_pull',side=side)
    if action=='in_band' and state=='returned' and current['mode']=='baseline':
        return dict(proposal,suggestion='check_again')
    return proposal


class Trial(prior.Trial):
    def verify_hold(self,tag,row,arrays):
        super().verify_hold(tag,row,arrays)
        if tag=='arrival':
            check(route.optical.bridge.optics.fingerprint(arrays)==row['digest'],'unbound loaded image')
            self.loaded_work = arrays

    def capture_hd(self,i):
        d,w = self.data,self.w
        before = self.snapshot()
        pose = s.arms(w)
        keys = d['recovery'].setdefault('observed',[])
        key = HD_KEYS[i]
        check(len(keys)==i and key not in d and key not in self.open_images
              and before.tick==HD_TICKS[i] and w.receiver.sequence==20 and w.next_arm==0,
              'invalid HD checkpoint')
        start = perf_counter_ns()
        pixels,shot,lens = bridge.capture(w.sim,w.cam,before.stamp,i+1,d['seed'])
        digest = route.optical.bridge.optics.fingerprint(pixels)
        check(digest not in [d[k]['digest'] for k in keys] and digest!=d['second_park']['digest'],
              'repeated HD observation')
        self.open_images[key] = pixels
        row = d[key] = dict(before=asdict(before),stamp=before.stamp,shutter=shot,arms=pose,
            steps=before.tick,digest=digest,lens=lens,main_serial=w.receiver.sequence)
        keys.append(key)
        _,event = self.measure_hd(self.ask_hold,self.reference,pixels)
        anchor = d['hold']['arrival']
        current = event['reply']['current']
        check(all(event['reply'][k]==anchor['reply'][k] for k in ('facts','points','measurement'))
              and event['ids'][0]==anchor['ids'][0] and current['transverse']['ids'][1]==digest
              and self.snapshot()==before and s.arms(w)==pose and w.receiver.sequence==20,
              'changed during HD observation')
        row.update(after=asdict(self.snapshot()),event=event,
                   process_ms=(perf_counter_ns()-start)*1.e-6)
        print('hd',key,before.tick,flush=True)

    def observe_wide(self,eye,key):
        super().observe_wide(eye,key)
        i = KEYS.index(key)
        if i:
            self.capture_hd(i-1)

    def passive(self,i,a):
        super().passive(i,a)
        row = self.data[HD_KEYS[i-1]]
        log = self.data['field']['passive'][-1]
        check(a.tick==row['steps']==log['tick'] and a.stamp==row['stamp'],'asynchronous comparison')
        row['proposal'] = propose(log['assessments'][-1],row['event'])

    def challenge(self):
        loaded = self.data['observations']['arrival']['call']['result']
        with route.optical.channel() as channel:
            self.measure_hd = route.combined(channel,self.loaded_work,loaded)
            super().challenge()
            try:
                self.capture_hd(4)
            except Exception:
                self.data['field']['complete'] = self.data['recovery']['complete'] = False
                raise


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
