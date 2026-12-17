"""Disposable P1 simulation. Each new stroke requires a fresh pair and an unspent optical veto."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_progress_session as prior
import phase4_chain_control as chain
from phase4_progress_session import (base,core,first,live,tracked,progress,check,arms,sync,at,
    paired,station,resident,aligned)
from phase4_chain_control import entry

lens = base.lens
MODE = 'visual_chain'
review,bind = paired.review,paired.bind


def script():
    raw = prior.script()
    for old,new in ((b'and seq<=20)',b'and seq<=36)'),
                    (b'{3,3,12,12,20,20}',b'{3,3,12,12,20,20,28,28,36,36}')):
        check(raw.count(old)==1,'changed shutter')
        raw = raw.replace(old,new)
    return raw


def session(info,serial):
    check(serial in range(21,37),'unexpected continuation WORK')
    with patch.object(lens,'SHOTS',1):
        live.original.SESSION(info,1)


def receipt(shot,cam,stamp,seq):
    n,side = divmod(seq-1,2)
    check(type(seq) is int and n in (3,4) and shot['work']==4+8*n and shot['serial']==seq
          and type(shot['work']) is type(shot['serial']) is int,'wrong paired shutter')
    core.post_receipt(dict(shot,work=12,serial=3+side),cam,stamp,3+side)


class Reader(prior.Reader):
    def capture(self,cam,stamp,role):
        if self.sequence<20:
            return super().capture(cam,stamp,role)
        check(20<=self.sequence<36 and self.count==(6 if self.sequence<28 else 8)
              and role=='work','unexpected continuation lens')
        with patch.multiple(lens,SHOTS=36,validate_session=session):
            raw,reply = lens.Retained.capture(self,cam,stamp,role)
        return live.original.entry.borrow.Fields(raw,self.buffers[role]),reply

    def auxiliary(self,cam,stamp,tag,index,kind):
        if self.count<6:
            return super().auxiliary(cam,stamp,tag,index,kind)
        check(not self.failed,'previous shutter failure')
        self.failed = True
        serial = self.count+1
        check(serial in range(7,11) and len(self.proofs)==self.count and self.sequence==4+8*index
              and self.stamp==stamp and cam==self.sensor and (tag,index,kind)==('park',(serial-1)//2,core.KINDS[(serial-1)%2]),
              'out-of-sequence review')
        w,h,_ = core.camera.VIEWS[kind]
        page = self.buffers[kind]
        key,nonce = page.request()
        shot,proof = self.sim.callScriptFunction('residentCapture',self.script,cam,stamp,key,nonce,serial)
        receipt(shot,cam,stamp,serial)
        resident.validate(proof,cam,self.targets[kind])
        raw = page.receive()
        check(len(raw[0])==3*w*h and len(raw[1])==4*w*h and self.sim.getSimulationTime()==stamp,
              'stale or incomplete review')
        self.proofs.append(dict(proof=proof,serial=serial,kind=kind,stamp=stamp))
        self.count,self.failed = serial,False
        return raw,shot


class World(prior.World):
    ticket = None

    def issue(self,position,name,args):
        check(self.ticket is None and position==self.position,'expired command')
        self.ticket = (position,name,args,self.sim.getSimulationTime())

    def call(self,name,*args):
        if not self.bitten or self.position<15 or name not in ('setRCMTarget','setGrip','setToolPose'):
            return super().call(name,*args)
        k = self.position
        token,self.ticket = self.ticket,None
        check(token==(k,name,args,self.sim.getSimulationTime()) and self.truth.strict and not self.markers
              and not self.receiver.failed and self.active is self.permit is self.authorizer is None
              and self.authorization is self.next_permit is self.adjustment is self.camera_ticket is None
              and self.spent and self.advanced,'unbound command')
        n,i = divmod(k-15,10)
        n += 2
        if k>=35:
            check(k<=45 and self.receiver.count==10 and self.receiver.sequence==36 and self.armed_verb is None
                  and name==('setGrip' if k in (36,37) else 'setToolPose')
                  and args[0]==self.index[self.cutter if k==35 else tuple(first.cut.SIDES)[k%2]],'unsafe return')
        elif i>=8:
            check(name=='setRCMTarget' and args[0]==self.index[self.view] and self.armed_verb is None
                  and self.receiver.sequence==12+8*n and 2*n+2<=self.receiver.count<=2*n+2+2*(i-8),
                  'unexpected camera command')
        else:
            _,j,_,verb = chain.ACTIONS[i]
            check(self.receiver.count==2*n+2 and self.receiver.sequence==4+8*n+j
                  and self.armed_verb==verb and args[0]==self.index[self.cutter]
                  and (name=='setToolPose' and len(args)==7 if verb is None else
                       name=='setGrip' and args[1:]==(verb,)),'unexpected stroke command')
        self.position += 1
        return sync.monitor.Synchronous.call(self,name,*args)

    def tool_command(self,arm,q,n=15):
        if not self.bitten or self.position<15:
            return super().tool_command(arm,q,n)
        if self.position>=38:
            check(arm in first.cut.SIDES and n==0 and self.on_step is None,'invalid support exit')
            self.issue(self.position,'setToolPose',(self.index[arm],*map(float,q)))
        else:
            check(arm==self.cutter and n==15 and self.ticket is not None,'invalid cutter command')
        return first.cut.SimWorld.tool_command(self,arm,q,n)

    def review_move(self,index,pose,stamp):
        if index<15:
            return super().review_move(index,pose,stamp)
        forward = index in (23,33)
        check(index in (23,24,33,34) and self.sim.getSimulationTime()==stamp and
              np.array_equal(pose,paired.fsm.REVIEW if forward else [3.,0.,.08]),'wrong review destination')
        self.issue(index,'setRCMTarget',(self.index[self.view],*map(float,pose)))
        try:
            check(first.cut.SimWorld.command(self,self.view,*pose,n=0),'camera refused')
        finally:
            self.ticket = None
        evidence = self.call('phase4RouteEvidence')
        check(self.position==index+1 and self.sim.getSimulationTime()==stamp
              and evidence['serial']==2*(index//10)+3+int(not forward) and evidence['accepted']
              and evidence['stamp']==stamp and evidence['forward']==forward and evidence['filtered']
              and len(evidence['rows'])==9 and all(r['accepted'] for r in evidence['rows'])
              and 'fault' not in evidence,'unverified camera route')
        return evidence


def acquire(pipe,narrow,entry,expose,guard):
    n = entry['work']['closures']
    token = (n,5+8*n)
    entry.update(token=list(token),accepted=False,acquisition_ms=[])
    wide,meta = expose('wide')
    start = perf_counter_ns()
    check(all(not a.flags.writeable for a in wide),'mutable wide exposure')
    pose = dict(R=np.asarray(entry['cam_R']),t=np.asarray(entry['cam_t']))
    mapped = aligned.candidate.response(*wide[:2],aligned.candidate.SETTING)
    digest = paired.host.optics.fingerprint(mapped)
    row = aligned.POST(pipe,mapped,token,False,pose)
    one = perf_counter_ns()-start+sum(meta['parts_ns'][2:])
    row.update(ready_to_reply_ms=one*1.e-6,post_bite_mm=entry['work']['post_mm'])
    entry.update(wide=row,wide_hash=digest,wide_digest=meta['digest'])
    guard()
    detail,other = expose('narrow')
    start = perf_counter_ns()
    check(all(not a.flags.writeable for a in detail),'mutable narrow exposure')
    call = narrow.read(detail)
    two = perf_counter_ns()-start+sum(other['parts_ns'][2:])
    call.update(ready_ms=two*1.e-6)
    entry.update(narrow=call,narrow_hash=other['digest'],processing_ms=(one+two)*1.e-6,
                 acquisition_ms=[meta['acquisition_ms'],other['acquisition_ms']])
    guard()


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
              and len(trial.raw)==145+104*n and w.truth.strict and not w.markers and w.far==.30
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
        acquire(*trial.channels[:2],pair,expose,still)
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


def first_witness(log):
    """Use the original parked pixels and current same-simulation-instant secondary observation."""
    reference_row = log['observations']['arrival']
    g = review.reference(reference_row,log['anchor'])
    review.after_open(g,log['advanced'])
    post,park = [log[k] for k in review.EYES]
    for i,row in enumerate((post,park)):
        check(row['clock']==live.clock.assess(True,row['ms']) and row['call']['late'] is False,
              'missing first parked reading')
        check(row['consumed'] is True and review.reading(g,row,i)==row['mm']
              and row['shutter']['sensor']==log['pair']['sensor']
              and row['q']==post['q'] and np.allclose(row['q'],reference_row['q'],atol=1e-6,rtol=0.)
              and row['jaws']==[0.,0.] and abs(row['stamp']-log['bite']['stamp']-.05*(45+i))<1e-7,
              'stale or misbound secondary view')
    return dict(tag='closed_secondary',closures=1,tick=12,stamp=park['stamp'],digest=park['digest'],
                mm=park['mm'],post_digest=post['digest'],post_mm=post['mm'],sensor=park['shutter']['sensor'],
                q=park['q'],jaws=park['jaws'])


class Trial(prior.Trial):
    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            super().handoff(data)
        except paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        check(data['released'] and data['ready'] and data['closures']==4,'incomplete visual chain')
        data.update(mode=MODE,state='WITHDRAWN_AND_RELEASED',returned=True)

    def measure(self,i):
        w,p,data = self.w,self.port,self.data
        tag = review.EYES[i]
        sim,sensor_id = w.sim,w.cam
        at(w.camera(),self.batch['station'])
        event = data[tag+'_guard'] = dict(ordinary=sync.sample(w,p.safe,False),work=[])
        start = perf_counter_ns()
        stamp = sim.getSimulationTime()
        q,jaws = p.q().copy(),p.grip().copy()
        check(w.bitten and w.position==3 and p.closed() and p.closures==1 and w.far==.30
              and not w.markers and w.on_step==self.watch and arms(w)==data['reverse'][-1]['after']
              and w.audit_plain()==self.r['plain'] and w.receiver.sequence==10+i and w.receiver.count==2
              and w.receiver.sim is sim and len(self.raw)==248+i and sensor_id==data['pair']['sensor']
              and np.allclose(q,self.entry,atol=1.e-6,rtol=0.) and np.allclose(jaws,0.,atol=1.e-6,rtol=0.)
              and abs(stamp-data['bite']['stamp']-.05*(45+i))<1.e-7
              and sync.gate(w,p.safe,event['work'],event['ordinary']),'unverified parked hold')
        initial = perf_counter_ns()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(sensor_id,stamp,'work')
            captured = perf_counter_ns()
            a,z,valid,pending = first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            arrays = first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not arr.flags.writeable for arr in arrays),'changed buffer')
        converted = perf_counter_ns()
        call = self.gauge_reader.read(arrays)
        sensed = perf_counter_ns()
        row = data[tag] = dict(stamp=stamp,steps=len(self.raw),q=q.tolist(),jaws=jaws.tolist(),
                               shutter=shutter,lens=w.receiver.session,digest=digest,call=call,
                               mm=None,consumed=False)
        self.open_images[tag] = arrays
        try:
            row['mm'] = review.reading(self.gauge,row,i)
        except (ValueError,bind.fsm.Stop) as exc:
            row['refusal'] = str(exc)
        solved = perf_counter_ns()
        check(w.receiver.sequence==11+i and not w.receiver.failed and p.closures==1
              and not w.markers and sensor_id==w.cam and p.closed() and w.on_step==self.watch
              and arms(w)==data['reverse'][-1]['after'] and sim.getSimulationTime()==stamp
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],atol=1.e-6,rtol=0.),
              'stale post-bite image')
        final = perf_counter_ns()
        times = [start,initial,captured,converted,sensed,solved,final]
        row['parts_ns'] = [b-a for a,b in zip(times,times[1:])]
        row['ms'] = (final-start)*1.e-6
        row['clock'] = live.clock.assess(row['mm'] is not None,row['ms'])
        row['consumed'] = row['clock']['functional']
        check(row['consumed'],row.get('refusal','missing post-bite image'))
        self.verify_hold(tag,row,arrays)

    def ensure(self,n,delta,observed,actions):
        w,p,d = self.w,self.port,self.data
        pair = d[chain.VISITS[n]]
        step = 145+104*n+delta
        check(w.bitten and w.spent and w.advanced and w.ticket is None and w.position==15+10*(n-2)+actions
              and w.truth.strict and not w.markers and w.far==.30 and w.cam==pair['sensor']
              and w.on_step==self.watch and not w.receiver.failed and w.receiver.sequence==4+8*n+observed
              and w.receiver.count==2*n+2 and p.closures==n+int(actions>=5) and p.closed()==(actions not in (3,4))
              and len(self.raw)==step and abs(w.sim.getSimulationTime()-pair['stamp']-.05*delta)<1.e-7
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
            row = d[key]
            check(row['consumed'] and row['stamp']==stamp and row['steps']==len(self.raw)
                  and row['shutter']['serial']==w.receiver.sequence and np.array_equal(p.q(),row['q'])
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

    def observe_chain(self,n,i,model):
        w,p,d = self.w,self.port,self.data
        cycle = d['cycles'][str(n)]
        tag,delta = chain.tags(n)[i],chain.STEPS[i]
        count = (1,1,2,2,3,4,8,8)[i]
        before = self.ensure(n,delta,i,count)
        check(before==cycle['actions'][-1]['after'] and tag not in d and len(cycle['hold'])==i,
              'unbound follow-up image')
        start = perf_counter_ns()
        stamp,q,jaws = w.sim.getSimulationTime(),p.q().copy(),p.grip().copy()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            a,z,valid,pending = first.host.convert(pool,raw,draw)
            rgb,signature = pending.result()
            arrays = first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not v.flags.writeable for v in arrays),'mutable image')
        self.open_images[tag] = arrays
        row = d[tag] = dict(stamp=stamp,q=q.tolist(),jaws=jaws.tolist(),steps=len(self.raw),shutter=shutter,
                            digest=signature,lens=w.receiver.session,consumed=True)
        try:
            check(signature==live.source.sensor.optics.fingerprint(arrays) and all(signature!=(
                d[k] if k in d else d['observations'][k])['digest'] for k in self.history.frames),
                'duplicate or changed image')
            prev = self.history.frames[chain.adjacent(n,i)]
            _,current,event = tracked.bridge.read(self.ask_hold,self.reference,prev,arrays,True)
            self.history.frames[tag] = current
            cycle['hold'][tag] = event
            ref = d['hold']['arrival']
            check(event['ids'][0]==ref['ids'][0] and all(event['reply'][k]==ref['reply'][k] for k in
                  ('facts','points','measurement')) and event['timing']['functional'],'support refused at '+tag)
            self.chart_eye.reset()
            frame = cycle['images'][tag] = live.eyes.capture(self.chart_eye,arrays)
            if i<4:
                chain.path.observe(frame,row,self.batch['station'],model,'near')
            else:
                row['decision'] = chain.inspect(row,frame,cycle['proof'],n,i,self.batch['station'],model)
            if i>=6:
                cycle['gauge'].append(self.gauge_reader.read(arrays))
            check(self.ensure(n,delta,i+1,count)==before and stamp==w.sim.getSimulationTime(),
                  'pose drift during WORK')
        except Exception:
            row['consumed'] = False
            raise
        finally:
            row['clock'] = live.clock.assess(row['consumed'],(perf_counter_ns()-start)*1.e-6)
        self.sample('visual_'+tag,True)

    def stroke(self,n):
        w,d = self.w,self.data
        cycle = d['cycles'][str(n)] = dict(actions=[],images={},hold={},gauge=[])
        model,limits,protocol = first.reach.constants()
        pose = self.batch['station']
        settings = self.batch['binding']['settings']
        self.phase('approach_'+str(n+1))
        cycle['approach'] = chain.approach(d,n,pose,model,limits)
        self.execute(n,0)
        self.observe_chain(n,0,model)
        w.steps(1)
        self.observe_chain(n,1,model)
        cycle['near'] = chain.near(d,n,pose,model,limits,protocol,settings)
        self.execute(n,1)
        self.observe_chain(n,2,model)
        w.steps(1)
        self.observe_chain(n,3,model)
        cycle['proof'] = chain.prepare(d,n,pose,model,limits)
        keys = chain.tags(n)[2:4]
        cycle['reserve'] = progress.reserve(self.open_interlock.veto,cycle['proof'],
            [cycle['images'][k] for k in keys],[d[k] for k in keys],pose,model)
        self.execute(n,2)
        self.observe_chain(n,4,model)
        self.execute(n,3)
        self.observe_chain(n,5,model)
        for i in range(4,8):
            self.execute(n,i)
        self.observe_chain(n,6,model)
        w.steps(1)
        self.observe_chain(n,7,model)
        self.phase('review_'+str(n+1))
        cycle['work'] = chain.work(d,n)
        visit(self,cycle['work'],n+1)

    def finish(self):
        p,w,d = self.port,self.w,self.data
        self.phase('withdraw')
        check(self.ensure(4,0,0,0)==d['fifth']['guards'][-1]['arms'],'changed terminal state')
        q = chain.withdrawal(self.open_interlock.veto,d)
        check(np.allclose(q,p.ready_q,atol=1.e-6,rtol=0.),'wrong ready pose')
        item = d['withdrawal'] = dict(start=w.sim.getSimulationTime(),q=q,before=arms(w))
        w.issue(35,'setToolPose',(w.index[w.cutter],*q))
        try:
            first.cut.Trial.move(self,np.asarray(q),True)
        finally:
            w.ticket = None
            item.update(end=w.sim.getSimulationTime(),steps=len(self.raw),after=arms(w))
        check(self.ensure(4,15,0,1)==item['after'] and p.ready(),'withdrawal failed')
        edges = self.sample('visual_ready',True)
        self.phase('release')
        check(p.safe() and p.ready() and w.position==36 and p.closures==4,'unsafe release')
        w.on_step = None
        for arm in first.cut.SIDES:
            angle = self.grip['open_rad']
            args = (w.index[arm],angle)
            w.issue(w.position,'setGrip',args)
            check(w.call('setGrip',*args) is True and all(abs(w.sim.getJointPosition(w.by[j])-angle)<1.e-6
                  for j in w.arm_cfg[arm]['grip_joints']),'support release failed')
        w.steps(2)
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            current = self.sample('release_'+str(k),False)
            check(p.ready() and p.closed() and np.array_equal(edges,current),'damage during release')
        check(w.position==46 and w.ticket is None and p.closures==4,'incomplete release')
        d['released'] = True

    def close_once(self):
        tracked.Trial.close_once(self)
        d = self.data
        self.phase('second_review')
        d['measured_progress'] = self.current_work()
        with patch.dict(first.host.packet.VIEWS,core.entry.camera.VIEWS):
            visit(self,d['measured_progress'],2)
            for n in (2,3):
                self.stroke(n)
            self.finish()


def worker(out,lua,port,jobs):
    with (entry.development(),patch.object(prior.pipeline,'second_pair',prior.retain_first),
          patch.object(review,'witness',first_witness),
          patch.multiple(base,Trial=Trial,Reader=Reader,World=World,script=script)):
        return base.worker(out,lua,port,jobs)


def seal(out,lua):
    with patch.object(base,'script',script):
        return base.seal(out,lua)
