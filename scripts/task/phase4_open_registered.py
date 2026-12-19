"""Paired third open placement. Keep the original reader and every motion guard."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns

import phase4_open_sync as control
import phase4_open_witness as eye
from phase4_open_sync import TAGS,TICKS,OFFSETS,check,active,bridge,source
from phase4_open_witness import START,END,repeat

LOADING = ContextVar('open_loading',default=None)


@contextmanager
def loading(frame,axes):
    """Only the initial immutable optical frame and its measured axis enter the reader."""
    check(LOADING.get() is None and axes['bound'] and axes['observed']
          and all(not x.flags.writeable for x in frame)
          and source.sensor.optics.fingerprint(frame)==axes['digest'],'unbound loading')
    token = LOADING.set((frame,axes['u']))
    try:
        yield
    finally:
        LOADING.reset(token)


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,old = active.measure(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.views,seq.held = {},{}
    if i<5:
        seq.views[TAGS[i]],seq.held[TAGS[i]] = arrays,old
    if i!=5 or eye.fault(old) is None:
        return ref,now,old
    check(LOADING.get() is not None and list(seq.held)==list(TAGS[:5])
          and seq.held[START]['ids'][1]==source.sensor.optics.fingerprint(previous)
          and all(seq.held[k].get('correspondence',{}).get('selected') for k in active.TAGS),
          'unconfirmed open references')
    frame,axis = LOADING.get()
    check(source.sensor.optics.fingerprint(eye.reference({'initial':frame},'initial'))==old['ids'][0],
          'different loading image')
    proposal = eye.register(ask,ref,frame,seq.held,seq.views,arrays,axis,old)
    receipt = dict(shadow=active.core(old),proposal=proposal)
    if not proposal['usable']:
        return ref,now,dict(old,open_check=receipt)
    initial = old['initial_reply']
    check(proposal['current']['measurement']==eye.span(initial,proposal['current'])
          and proposal['current']['measurement']['action']=='in_band','unconfirmed local support')
    value = dict(ids=old['ids'],initial_reply=initial,reply=dict(initial,current=proposal['current']),
                 open_check=receipt,timing=repeat.clock.assess(True,(perf_counter_ns()-start)*1.e-6))
    return ref,now,value


def observe(d,images,loaded,hd,direct,radii):
    """Use the primary pair only, even when passive repeats are available."""
    active.dual.confirmed(d)
    origins = active.origin_frames(d,images)
    last = d['recovery']['observed'][-1]
    wide = 'dual_'+hd
    a = d['observations']['arrival']
    keys = ('second_park',active.dual.key(0),last,d['dual_evidence'][last]['wide'],hd,wide)
    check(hd in (START,END) and d[wide]['paired_digest']==d[hd]['digest']
          and d[wide]['steps']==d[hd]['steps'] and d[wide]['stamp']==d[hd]['stamp']
          and d[hd]['consumed'] and d[hd]['decision']['digest']==d[hd]['digest']
          and d['cycles']['2']['hold'][hd]['timing']['functional']
          and active.permit(d['row_evidence'],active.TAGS[-1]),'unconfirmed primary shutter')
    value = eye.witness(a['call']['result'],d['hold']['arrival']['reply'],loaded,origins,
                        (images[hd],images[wide]),direct,radii)
    check(value['images']==[a['digest'],*(d[k]['digest'] for k in keys)],'different wide images')
    return value


def permit(log,held,hd):
    check(list(log)==[START,END][:1+int(hd==END)] and not log[hd]['authority'],
          'missing primary wide check')
    if hd==START:
        return log[hd]['quiet']
    receipt = held[hd].get('open_check')
    if not receipt:
        return log[START]['quiet'] and log[END]['quiet']
    proposal = receipt['proposal']
    check(proposal['ids']==held[hd]['ids'] and proposal.get('current')==held[hd]['reply']['current'],
          'different local support')
    return eye.corroborated(log[START],log[END],proposal)


class Trial(control.Trial):
    def observe_chain(self,n,i,model):
        if n!=2 or i not in (4,5):
            return super().observe_chain(n,i,model)
        start = perf_counter_ns()
        d = self.data
        hd = TAGS[i]
        with loading(self.loaded_work,d['observations']['arrival']['call']['result']):
            super().observe_chain(n,i,model)
        def fixed():
            check(not self.port.closed() and self.port.closures==2,'not open before third stroke')
            return self.ensure(n,bridge.chain.STEPS[i],i+1,i-1)
        pose = fixed()
        log = d.setdefault('open_evidence',{})
        check(hd not in log,'repeated open check')
        _,direct = repeat.primary.PRIMARY(self.ask_hold,None,self.open_images[hd])
        held = d['cycles']['2']['hold']
        check(direct['ids'][0]==held[hd]['ids'][1],'different primary image')
        log[hd] = observe(d,self.open_images,self.loaded_work,hd,direct['reply'],
                          self.batch['binding']['dual_confirmation']['radii'])
        accepted = permit(log,held,hd)
        log[hd]['clock'] = repeat.clock.assess(accepted,(perf_counter_ns()-start)*1.e-6)
        print('open evidence',hd,accepted,flush=True)
        check(accepted and fixed()==pose,'unconfirmed open support')

    def execute(self,n,i):
        if n==2 and i in (3,4):
            d = self.data
            log = d.get('open_evidence',{})
            hd = (START,END)[i-3]
            check(permit(log,d['cycles']['2']['hold'],hd) and all(q['clock']['functional']
                  for q in log.values()),'motion without synchronized open checks')
        return super().execute(n,i)
