"""Step-aware V9 continuation after a six-tick closed optical pause.

The sealed V9 code has absolute step guards. These versions retain the original
optical and motion tests and account for every additional physical step.
"""
from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_chain_session as session
from phase4_chain_session import (first,live,chain,check,arms,at,core,station,sync,paired,progress)
from phase4_chain_control import geo,distance,path,STEPS,VISITS,previous,prior_views
import phase4_terminal_hold as terminal
from phase4_terminal_hold import TAGS,stationary,permission
from phase4_cut_progress import review

PAUSE = 6
PARK = ('resume_a','resume_b')


def base_step(n):
    check(n in (2,3,4),'unknown stroke')
    return 145+104*n+PAUSE


def approach(d,n,station,model,limits):
    last = d[VISITS[n]]
    keys = previous(n)[2:]
    if n==2:
        rec = d['resume']
        check(rec['complete'] and rec['tick']==base_step(2) and rec['serial']==20
              and rec['source']==last['work']['digest'] and rec['sensor']==last['sensor']
              and last['stamp']==d['second_park']['stamp'] and last['work']['tick']==20
              and [d[k]['digest'] for k in keys]==[last['work']['post_digest'],last['work']['digest']],
              'unverified closed interruption')
        rows = [d[k] for k in PARK]
        check([r['shutter']['serial'] for r in rows]==[1,2]
              and all(r['shutter']['role']=='resume' and r['main_serial']==20 and
                      r['q']==last['work']['q'] and r['jaws']==last['work']['jaws'] and
                      r['shutter']['sensor']==last['sensor'] for r in rows)
              and len({d[k]['digest'] for k in (*keys,*PARK)})==4,'stale or displaced reacquisition')
        plan = path.approach([rec['images'][k] for k in PARK],rows,station,model,limits)
        check(abs(plan['stamp']-last['stamp']-.05*PAUSE)<1.e-7 and plan['serial']==2
              and plan['digests']==rec['digests'],'invalid restart witness')
        # Auxiliary exposure sequence and resident WORK sequence are distinct.
        plan.update(auxiliary_serial=plan['serial'],serial=rec['serial'])
    else:
        plan = path.approach([prior_views(d,n)[k] for k in keys],[d[k] for k in keys],station,model,limits)
        check(plan['digests']==[last['work']['post_digest'],last['work']['digest']]
              and plan['stamp']==last['stamp'] and last['work']['tick']==plan['serial']==4+8*n,
              'missing fourth approach evidence')
    verdict = last['verdict']
    check(last['accepted'] and last['sensor']==plan['sensor'] and plan['steps']==base_step(n)
          and verdict['closures']==n and verdict['status']=='BELOW_CERT'
          and verdict['prefix']==plan['prefix']==2*n+1,'unverified visual continuation')
    return plan


def inspect(row,frame,proof,n,i,station,model):
    result = frame['result']
    shot = row['shutter']
    check(i in range(4,8) and shot['stamp']==row['stamp'] and row['steps']==base_step(n)+STEPS[i]
          and abs(row['stamp']-proof['stamp']-.05*(STEPS[i]-32))<1.e-7
          and shot['serial']==5+8*n+i and shot['sensor']==proof['sensor'] and result['bound']
          and result['digest']==row['digest'] and path.digest(row['digest'])
          and row['digest'] not in proof['ids'],'stale image')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    tip = R@geo.array(result['tip_m'],(3,))+t
    q = geo.array(row['q'],(6,))
    error = distance(tip,model.pose(q)[:,3])
    check(error<=.40,'tool contradicts image')
    value = dict(digest=row['digest'],encoder_mm=error,tip_m=tip.tolist())
    if i<6:
        check(result['jaw']=='open' and np.allclose(row['jaws'],.5,rtol=0.,atol=1.e-6)
              and np.allclose(q,proof['end_q' if i==5 else 'q'],rtol=0.,atol=1.e-6)
              and (i==4 or all(distance(tip,np.asarray(target))<=.40 for target in proof['targets'])),
              'unconfirmed open pose')
    else:
        check(result['jaw']=='closed' and row['jaws']==[0.,0.],'not parked closed')
        # A terminal slit has no next interior aim point. Only REVIEW can authorize withdrawal.
        if n==2:
            value['prefix'] = path.observe(frame,row,station,model,'remote')['prefix']
            check(value['prefix']==7,'missing progress before terminal stroke')
    return value


def witness(anchor,original,prior,arrival,open_view,rows,calls,closures):
    """Use the intact-to-current span in each parked view, independent of the chart landmark."""
    check(type(closures) is int and 2<=closures<=4 and prior['closures']==closures-1
          and prior['tag']=='closed_secondary' and prior['tick']==4+8*(closures-1)
          and prior['stamp']<arrival['stamp'] and len(rows)==len(calls)==2,
          'wrong prior review')
    g = review.reference(original,anchor)
    serial = 4+8*closures
    step = 353 if closures==2 else base_step(closures)
    result = open_view['result']
    check(arrival['consumed'] and arrival['steps']==step-54 and result['jaw']=='open'
          and result['bound'] and result['digest']==arrival['digest']==arrival['decision']['digest']
          and arrival['shutter']['serial']==serial-2 and arrival['stamp']==arrival['shutter']['stamp']
          and prior['sensor']==arrival['shutter']['sensor']==original['shutter']['sensor']
          and np.allclose(arrival['jaws'],.5,rtol=0.,atol=1.e-6),'missing open observation')
    cue = dict(result=dict(result,span_mm=None),ms=open_view['ms'],late=not open_view['timely_200_ms'])
    check(g.observe(arrival['stamp'],arrival['digest'],cue) is None,'uncleared reference')
    readings = []
    for i,(row,call) in enumerate(zip(rows,calls,strict=True)):
        frame = row['shutter']
        check(row['steps']==step-1+i and row['stamp']==frame['stamp'] and row['consumed'] is True
              and abs(row['stamp']-arrival['stamp']-.05*(53+i))<1.e-7
              and frame['serial']==serial-1+i and frame['sensor']==prior['sensor']
              and row['q']==rows[0]['q'] and np.allclose(row['q'],original['q'],rtol=0.,atol=1.e-6)
              and row['jaws']==[0.,0.] and call['result']['jaw']=='closed'
              and row['digest']==row['decision']['digest'] and row['digest'] not in
              (prior['digest'],prior['post_digest']),'unbound parked image')
        value = g.observe(row['stamp'],row['digest'],call)
        check(value is not None and value.mm>max(prior['mm'],prior['post_mm']),'no visual progress')
        readings.append(value.mm)
    post,park = rows
    return dict(tag='closed_secondary',closures=closures,tick=serial,stamp=park['stamp'],digest=park['digest'],
                mm=readings[1],post_digest=post['digest'],post_mm=readings[0],sensor=prior['sensor'],
                q=park['q'],jaws=park['jaws'])


def confirmed(d):
    stationary(d)
    held = d['cycles']['3']['hold']
    ids = []
    for j,k in enumerate(TAGS):
        event,row = held[k],d[k]
        tick = j+35
        check(event['passive']==permission(dict(event,timing=event['active_test']),tick,False)
              and event['passive']['accepted'] and event['timing']['functional']
              and row['consumed'] and row['jaws']==[0.,0.] and row['steps']==base_step(4)-1+j
              and row['shutter']['serial']==tick and row['shutter']['stamp']==row['stamp']
              and event['ids'][0]==d['hold']['arrival']['ids'][0],'no passive confirmation')
        ids.append(event['ids'][1])
    a,b = (d[k] for k in TAGS)
    check(len(set(ids+[held[TAGS[0]]['ids'][0]]))==3 and a['digest']!=b['digest']
          and a['q']==b['q'] and abs(b['stamp']-a['stamp']-.05)<1.e-7,'stale support pair')


def visit(trial,work,n):
    w,p,data = trial.w,trial.port,trial.data
    veto = trial.open_interlock.veto
    stamp,home = work['stamp'],trial.batch['binding']['camera']
    tag = chain.VISITS[n]
    pos = 13+10*(n-2)
    last = data['follow'] if n==2 else data['cycles'][str(n-1)]
    park = data['second_park' if n==2 else chain.tags(n-1)[-1]]
    previous = last['actions'][-1]['after']
    plain = w.audit_plain()
    live.first_review.grade.static(trial.r['plain'],plain)
    check(veto.phase=='review' and veto.last.closures==n-1 and w.position==pos and w.receiver.count==2*n
          and len(w.receiver.proofs)==2*n and park['digest']==work['digest']
          and park['stamp']==stamp,'unprepared review')
    pair = data[tag] = dict(work=work,stamp=stamp,sensor=w.cam,pose=trial.batch['binding']['review'],
                               frames={},guards=[],accepted=False,route_audit=[],render_targets=w.receiver.targets)
    start = perf_counter_ns()

    def guard(pose,target):
        actual = w.camera()
        snapshot = arms(w)
        at(actual,target)
        check(snapshot==previous and p.closures==n and p.closed() and w.receiver.sequence==4+8*n
              and np.array_equal(p.q(),work['q']) and np.array_equal(p.grip(),work['jaws'])
              and stamp==w.sim.getSimulationTime() and not w.receiver.failed and w.cam==work['sensor']
              and len(trial.raw)==145+104*n+(PAUSE if n>2 else 0) and w.truth.strict and not w.markers and w.far==.30
              and w.on_step==trial.watch and w.audit_plain()==plain
              and np.allclose(w.target_of(w.view),pose,atol=1.e-7,rtol=0.),'changed paired review state')
        sample = sync.sample(w,p.safe,True)
        check(sample['stamp']==stamp,'stale guard')
        pair['guards'].append(dict(pose=pose,actual=station(actual),sample=sample,arms=snapshot))
        return actual

    def still():
        core.entry.live.check_camera(guard(pair['pose'],pair),pair)
        check(pair['guards'][-1]['sample']['digest']==pair['guards'][1]['sample']['digest'],
              'changed review snapshot')

    def expose(kind):
        arrays,meta = core.entry.borrow.expose(w,'park',n,kind,stamp,data['seed'])
        trial.optical.append((meta,arrays))
        pair['frames'][kind] = meta
        return arrays,meta

    data['before_'+tag] = station(guard(home,trial.batch['station']))
    pair['route_audit'].append(w.review_move(pos,pair['pose'],stamp))
    try:
        pair.update(station(guard(pair['pose'],trial.batch['review'])))
        session.acquire(*trial.channels[:2],pair,expose,still)
        result = paired.reconcile(veto,pair,trial.current_work() if n==2 else chain.work(data,n-1),n)
        still()
        pair.update(accepted=True,verdict=vars(result).copy())
    except paired.fsm.Stop as exc:
        pair.update(refusal=str(exc))
    finally:
        if not pair['accepted']:
            veto.phase = 'stopped'
        pair['route_audit'].append(w.review_move(pos+1,home,stamp))
        pair.update(returned=station(guard(home,trial.batch['station'])),render_proofs=w.receiver.proofs[2*n:],
                    elapsed_ms=(perf_counter_ns()-start)*1.e-6)
    check(pair['accepted'] and w.receiver.count==2*n+2,pair.get('refusal','paired review refused'))


class Continuation:
    def ensure(self,n,delta,observed,actions):
        w,p,d = self.w,self.port,self.data
        pair = d[chain.VISITS[n]]
        if n==2 and not d.get('resume',{}).get('complete'):
            check(delta==observed==actions==0,'premature continuation')
            return super().ensure(n,delta,observed,actions)
        step = base_step(n)+delta
        elapsed = delta+(PAUSE if n==2 else 0)
        check(w.bitten and w.spent and w.advanced and w.ticket is None and w.position==15+10*(n-2)+actions
              and w.truth.strict and not w.markers and w.far==.30 and w.cam==pair['sensor']
              and w.on_step==self.watch and not w.receiver.failed and w.receiver.sequence==4+8*n+observed
              and w.receiver.count==2*n+2 and p.closures==n+int(actions>=5) and p.closed()==(actions not in (3,4))
              and len(self.raw)==step and abs(w.sim.getSimulationTime()-pair['stamp']-.05*elapsed)<1.e-7
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],rtol=0.,atol=1.e-7)
              and p.safe(),'invalid continuation instant')
        at(w.camera(),self.batch['station'])
        live.first_review.grade.static(self.r['plain'],w.audit_plain())
        state = arms(w)
        check(all(state[a]==d['adjustment']['after'][a] for a in first.cut.SIDES),'support pose changed')
        return state

    def execute(self,n,i):
        w,p,d = self.w,self.port,self.data
        cycle = d['cycles'][str(n)]
        delta,j,duration,verb = chain.ACTIONS[i]
        before = self.ensure(n,delta,j,i)
        stamp = w.sim.getSimulationTime()
        actions = cycle['actions']
        last = actions[-1]['after'] if i else d[chain.VISITS[n]]['guards'][-1]['arms']
        value = chain.motion(cycle,i)
        veto = self.open_interlock.veto
        check(len(actions)==i and before==last and veto.last.closures==n and veto.last.prefix==cycle['approach']['prefix']
              and veto.phase==('advance' if i<2 else 'review') and len(cycle['hold'])==j
              and all(item['timing']['functional'] for item in cycle['hold'].values()),'unconfirmed stroke state')
        if i<=4:
            key = chain.tags(n)[j-1] if j else chain.previous(n)[-1]
            starting = n==2 and i==0
            row = d[PARK[-1]] if starting else d[key]
            serial = row['main_serial'] if starting else row['shutter']['serial']
            check(row['consumed'] and row['stamp']==stamp and row['steps']==len(self.raw)
                  and serial==w.receiver.sequence and np.array_equal(p.q(),row['q'])
                  and np.array_equal(p.grip(),row['jaws']) and (i<3 or row['decision']['digest']==row['digest']),
                  'decision no longer current')
        if 2<=i<=4:
            proof,reserve = cycle['proof'],cycle['reserve']
            check(reserve['start_q']==proof['q'] and reserve['end_q']==proof['end_q']
                  and reserve['token']==list(veto.last.token),'unbound reservation')
        pos = w.position
        name = 'setToolPose' if verb is None else 'setGrip'
        args = (w.index[w.cutter],*(map(float,value) if verb is None else [value]))
        action = dict(start=stamp,before=before,position=pos,serial=w.receiver.sequence,value=value,name=name)
        actions.append(action)
        self.phase('stroke_'+str(n+1)+'_'+str(i))
        w.issue(pos,name,args)
        try:
            if verb is None:
                first.cut.Trial.move(self,np.asarray(value),i!=3)
            else:
                first.cut.Trial.scissors(self,verb==.5)
        finally:
            w.ticket = None
            action.update(after=arms(w),steps=len(self.raw),end=w.sim.getSimulationTime())
        check(self.ensure(n,delta+duration,j,i+1)==action['after'] and (verb is None or
              np.array_equal(before['psm2']['q'],p.q())),'motion receipt mismatch')
        self.sample('visual_step_'+str(n+1)+'_'+str(i),True)


@contextmanager
def development():
    with (patch.multiple(chain,approach=approach,inspect=inspect),patch.object(session,'visit',visit),
          patch.object(progress,'witness',witness),patch.object(terminal,'confirmed',confirmed)):
        yield
