"""Two real consecutive closed-stage exposures. Terminal observation only, never a release."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

import numpy as np

import phase4_recovered_stage as parent
import phase4_repeat_support as repeat
import phase4_static_retry as passive
from phase4_recovered_stage import (World,active,adjacent,origin_frames,s,first,chain,check)
from phase4_static_retry import eye

TIMES = (515,516)
KEYS = ('third_stage','third_settled')


def review(original,transfer,report,peaks,radii):
    observed = eye.original(original)
    reanchored = eye.original(transfer)
    x = eye.evidence(report,peaks,reanchored,radii)
    def allowed(v):
        if v['accepted']:
            return (v['branches']['selected']['action']=='in_band'
                    and all(q['action'] in ('missing','in_band') for q in v['branches'].values())
                    and v.get('previous',{}).get('action') in (None,'missing','in_band'))
        return eye.eligible(v)
    check(observed['ids']==reanchored['ids'] and not x['authority'],'changed original image')
    return dict(current=observed,transfer=reanchored,reading=x,within_band=x['joint'],
                stationary=peaks['bracket'],eligible=bool(allowed(observed) and allowed(reanchored)
                  and x['joint'] and peaks['bracket']),authority=False)


def optical(ask,reference,previous,arrived,axes,loaded,origins,images,radii,event):
    _,_,test = repeat.READ(ask,reference,previous,images[0],True)
    _,shot = adjacent.PRIMARY(ask,None,images[0])
    check(shot['ids']==[event['ids'][1]]*2 and loaded['facts']==test['reply']['facts'],'changed origin')
    report = eye.observer.measure(active.read_pair,axes,loaded,arrived,origins,images,shot['reply'],radii)
    peaks = eye.peak.observe(origins['restart'][1],images[1],np.asarray(axes['u'],float))
    summary = review(event,test,report,peaks,radii)
    return dict(transfer=test,direct=shot['reply'],report=report,peaks=peaks,summary=summary)


def double(items):
    check(list(items)==list(KEYS),'missing exposure')
    a,b = [items[k]['summary'] for k in KEYS]
    first,last = a['reading'],b['reading']
    ids = [*first['anchors'],first['hd'],first['wide'],last['hd'],last['wide']]
    check(first['anchors']==last['anchors'] and len(ids)==len(set(ids))==9
          and a['current']['ids'][0]==b['current']['ids'][0]
          and a['current']['ids'][1]!=b['current']['ids'][1] and not a['authority'] and not b['authority'],
          'unbound closed pair')
    return a['eligible'] and b['eligible']


class Trial(parent.Trial):
    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            s.prior.Trial.handoff(self,data)
        except s.paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        check(data['closed'] and not data['ready'] and not data['returned'] and not data['released']
              and data['closures']==2 and data['still']['complete'] and self.w.locked
              and self.open_interlock.veto.phase=='stopped','incomplete passive inspection')
        data.update(mode=parent.fixture.base.MODE,state='CLOSED_REVIEW_COMPLETE')

    def next_frame(self):
        w,p,d = self.w,self.port,self.data
        tag = KEYS[1]
        before = self.ensure(2,32,3,2)
        check(before==d['cycles']['2']['actions'][-1]['after'] and tag not in self.open_images
              and tag not in d and w.position==17 and w.ticket is None and w.next_arm==0
              and self.open_interlock.veto.phase=='stopped','unexpected motion')
        stamp = w.sim.getSimulationTime()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            a,z,valid,pending = first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            pixels = first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not v.flags.writeable for v in pixels)
                  and digest==s.live.source.sensor.optics.fingerprint(pixels)
                  and self.ensure(2,32,4,2)==before and stamp==w.sim.getSimulationTime()
                  and digest!=d[KEYS[0]]['digest'],'unbound or stale native exposure')
        self.open_images[tag] = pixels
        d[tag] = dict(stamp=stamp,q=p.q().tolist(),jaws=p.grip().tolist(),steps=len(self.raw),shutter=shutter,
                      digest=digest,lens=w.receiver.session,consumed=True,passive=True)
        self.sample('visual_'+tag,True)

    def inspect(self,i,model):
        w,d = self.w,self.data
        cycle = d['cycles']['2']
        log = d['still']
        tag,aux = KEYS[i],'dual_'+KEYS[i]
        check(w.receiver.sequence==23+i and len(self.raw)==TIMES[i] and self.port.closed()
              and self.open_interlock.veto.phase=='stopped' and w.ticket is None and not w.locked
              and len(cycle['hold'])==2+i and 'reserve' not in cycle and len(cycle['actions'])==2,
              'unbound stationary observation')
        def guard():
            state = self.ensure(2,31+i,3+i,2)
            check(w.sim.getSimulationTime()==d[tag]['stamp'] and state==cycle['actions'][-1]['after']
                  and w.next_arm==0 and w.epoch==log['epoch'] and self.open_interlock.veto.phase=='stopped'
                  and w.ticket is None and self.port.closed(),'changed placement or authorization')
            return state
        start = perf_counter_ns()
        state = guard()
        arrays = self.open_images[tag]
        prev = self.history.frames[chain.adjacent(2,2+i)]
        seq = passive.detector.read
        check(isinstance(seq,repeat.Sequence) and seq.index==2+i,'wrong native sequence')
        _,current,event = seq(self.ask_hold,self.reference,prev,arrays,True)
        self.history.frames[tag] = current
        cycle['hold'][tag] = event
        self.take_confirmation_view(aux,tag,22+i,guard)
        item = optical(self.ask_hold,self.reference,self.history.frames['third_confirm'],self.loaded_work,
                       d['observations']['arrival']['call']['result'],d['hold']['arrival']['reply'],
                       origin_frames(d,self.open_images),[arrays,self.open_images[aux]],
                       self.batch['binding']['dual_confirmation']['radii'],event)
        check(seq.index==3+i and guard()==state,'changed observation count or state')
        self.chart_eye.reset()
        frame = cycle['images'][tag] = s.live.eyes.capture(self.chart_eye,arrays)
        geometry = None
        try:
            chain.path.observe(frame,d[tag],self.batch['station'],model,'near')
        except ValueError as exc:
            geometry = str(exc)
        check(guard()==state,'stationary camera moved')
        log['views'][tag] = dict(item,arms=state,chart_error=geometry,ms=(perf_counter_ns()-start)*1.e-6)
        print('closed reinspection',tag,len(self.raw),flush=True)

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
        check(self.ensure(2,32,4,2)==before and self.open_interlock.veto.phase=='stopped'
              and 'reserve' not in cycle and not w.next_arm and w.position==17 and len(self.raw)==516
              and d['closures']==2 and self.port.closed() and 'third_open' not in d,'unexpected motion')
        log['complete'] = True
