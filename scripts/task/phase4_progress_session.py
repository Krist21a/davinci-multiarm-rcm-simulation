"""Third camera visit at a frozen two-bite state. No third motion or withdrawal."""
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_second_bite_tracking as tracked
import phase4_cut_progress as progress
import phase4_review_pipeline as pipeline
import run_phase4_aligned_review as aligned
import run_phase4_resident_review as resident
from phase4_second_bite_session import first,sync,check,arms,at,control,live,MODE
from phase4_cut_progress import paired

base = tracked.prior
core = live.CORE
station = core.station
ORDER = tracked.ORDER


def script():
    src = tracked.script()
    key = b'local required = {3,3,12,12}'
    check(src.count(key)==1,'wrong original paired shutter')
    return src.replace(key,b'local required = {3,3,12,12,20,20}')


def receipt(shot,cam,stamp,seq):
    check(type(seq) is int and seq in (5,6) and shot['work']==20 and shot['serial']==seq
          and type(shot['work']) is type(shot['serial']) is int,'unexpected third shutter')
    # The same parked lens and optical format apply to both post-cut pairs.
    core.post_receipt(dict(shot,work=12,serial=seq-2),cam,stamp,seq-2)


class Reader(tracked.Reader):
    def auxiliary(self,cam,stamp,tag,index,kind):
        if self.count<4:
            return super().auxiliary(cam,stamp,tag,index,kind)
        check(not self.failed,'previous shutter failure')
        self.failed = True
        serial = self.count+1
        check(serial in (5,6) and len(self.proofs)==self.count and self.sequence==20
              and self.stamp==stamp and cam==self.sensor and (tag,index,kind)==('park',2,core.KINDS[serial-5]),
              'out-of-sequence third visit')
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


class World(tracked.World):
    camera_ticket = None

    def call(self,name,*args):
        if not self.bitten or self.position<13 or name not in ('setRCMTarget','setGrip','setToolPose'):
            return super().call(name,*args)
        token,self.camera_ticket = self.camera_ticket,None
        check(self.position in (13,14) and name=='setRCMTarget' and self.active is None
              and self.authorization is self.permit is self.authorizer is self.armed_verb is None
              and self.next_permit is self.adjustment is None and self.spent and self.advanced
              and not self.markers and self.truth.strict and self.receiver.sequence==20
              and (self.receiver.count==4 if self.position==13 else self.receiver.count in (4,5,6))
              and args[0]==self.index[self.view]
              and token==(self.position,args,self.sim.getSimulationTime()),'only paired camera motion allowed')
        self.position += 1
        return sync.monitor.Synchronous.call(self,name,*args)

    def review_move(self,index,pose,stamp):
        check(index==self.position and index in (13,14) and self.camera_ticket is None
              and np.array_equal(pose,paired.fsm.REVIEW if index==13 else [3.,0.,.08])
              and self.sim.getSimulationTime()==stamp,'unexpected review motion')
        self.camera_ticket = index,(self.index[self.view],*map(float,pose)),stamp
        try:
            check(first.cut.SimWorld.command(self,self.view,*pose,n=0),'camera motion refused')
        finally:
            self.camera_ticket = None
        check(self.position==index+1 and self.sim.getSimulationTime()==stamp,'moved during review')
        evidence = self.call('phase4RouteEvidence')
        check(evidence['serial']==index-8 and evidence['accepted'] and evidence['stamp']==stamp
              and evidence['forward']==(index==13) and evidence['filtered'] and len(evidence['rows'])==9
              and all(r['accepted'] for r in evidence['rows']) and 'fault' not in evidence,
              'missing camera route evidence')
        return evidence


def retain_first(pool,pipe,narrow,veto,entry,expose,guard,current):
    """Only a confirmed first review can supply the next live conservative advance."""
    try:
        check(veto.phase=='review' and veto.last is not None and veto.last.closures==0,
              'missing committed reference')
        pipeline.acquire(pool,pipe,narrow,entry,expose,guard,False)
        result = paired.after_first(veto,entry,current())
        guard()
        entry.update(accepted=True,verdict=vars(result).copy())
    except paired.fsm.Stop as exc:
        entry.update(accepted=False,refusal=str(exc))
    finally:
        if not entry.get('accepted'):
            veto.phase = 'stopped'


def acquire(pipe,narrow,entry,expose,guard):
    token = (2,21)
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


def visit(trial,work):
    w,p,data = trial.w,trial.port,trial.data
    veto = trial.open_interlock.veto
    stamp,home = work['stamp'],trial.batch['binding']['camera']
    previous = data['follow']['actions'][-1]['after']
    plain = w.audit_plain()
    live.first_review.grade.static(trial.r['plain'],plain)
    check(veto.phase=='review' and veto.last.closures==1 and w.position==13 and w.receiver.count==4
          and len(w.receiver.proofs)==4 and data['second_park']['digest']==work['digest']
          and data['second_park']['stamp']==stamp,'unprepared review')
    pair = data['third'] = dict(work=work,stamp=stamp,sensor=w.cam,pose=trial.batch['binding']['review'],
                               frames={},guards=[],accepted=False,route_audit=[],render_targets=w.receiver.targets)
    start = perf_counter_ns()

    def guard(pose,target):
        actual = w.camera()
        snapshot = arms(w)
        at(actual,target)
        check(snapshot==previous and p.closures==2 and p.closed() and w.receiver.sequence==20
              and np.array_equal(p.q(),work['q']) and np.array_equal(p.grip(),work['jaws'])
              and stamp==w.sim.getSimulationTime() and not w.receiver.failed and w.cam==work['sensor']
              and len(trial.raw)==353 and w.truth.strict and not w.markers and w.far==.30
              and w.on_step==trial.watch and w.audit_plain()==plain
              and np.allclose(w.target_of(w.view),pose,atol=1.e-7,rtol=0.),'changed third review state')
        sample = sync.sample(w,p.safe,True)
        check(sample['stamp']==stamp,'stale guard')
        pair['guards'].append(dict(pose=pose,actual=station(actual),sample=sample,arms=snapshot))
        return actual

    def still():
        core.entry.live.check_camera(guard(pair['pose'],pair),pair)
        check(pair['guards'][-1]['sample']['digest']==pair['guards'][1]['sample']['digest'],
              'changed review snapshot')

    def expose(kind):
        arrays,meta = core.entry.borrow.expose(w,'park',2,kind,stamp,data['seed'])
        trial.optical.append((meta,arrays))
        pair['frames'][kind] = meta
        return arrays,meta

    data['before_third'] = station(guard(home,trial.batch['station']))
    pair['route_audit'].append(w.review_move(13,pair['pose'],stamp))
    try:
        pair.update(station(guard(pair['pose'],trial.batch['review'])))
        acquire(*trial.channels[:2],pair,expose,still)
        result = paired.reconcile(veto,pair,trial.current_work(),2)
        still()
        pair.update(accepted=True,verdict=vars(result).copy())
    except paired.fsm.Stop as exc:
        pair.update(refusal=str(exc))
    finally:
        veto.phase = 'stopped'
        pair['route_audit'].append(w.review_move(14,home,stamp))
        pair.update(returned=station(guard(home,trial.batch['station'])),render_proofs=w.receiver.proofs[4:],
                    elapsed_ms=(perf_counter_ns()-start)*1.e-6)
    check(pair['accepted'] and w.receiver.count==6,pair.get('refusal','third review refused'))


class Trial(tracked.Trial):
    def command(self,i,value):
        if i==0:
            d = self.data
            d['reserve'] = progress.reserve(self.open_interlock.veto,d['follow']['proof'],
                [d['landmarks'][k] for k in control.STAGED],[d[k] for k in control.STAGED],
                self.batch['station'],first.reach.constants()[0])
        super().command(i,value)

    def current_work(self):
        d = self.data
        return progress.witness(d['anchor'],d['observations']['arrival'],d['second']['work'],d['second_arrival'],
            d['landmarks']['second_arrival'],[d[k] for k in control.POST],d['post_gauge'],2)

    def observe_extra(self,index,model):
        super().observe_extra(index,model)
        if index>=2:
            key = control.EXTRA[index]
            self.data.setdefault('post_gauge',[]).append(self.gauge_reader.read(self.open_images[key]))
            check(self.guard(control.STEPS[index],17+index,13,2,True)==self.data['follow']['actions'][-1]['after'],
                  'moving gauge view')

    def close_once(self):
        super().close_once()
        d = self.data
        d['follow']['complete'] = False
        self.phase('second_review')
        d['measured_progress'] = self.current_work()
        with patch.dict(first.host.packet.VIEWS,core.entry.camera.VIEWS):
            visit(self,d['measured_progress'])
        d['follow']['complete'] = True


def worker(out,lua,port,jobs):
    with (paired.development(),patch.object(pipeline,'second_pair',retain_first),
          patch.multiple(base,Trial=Trial,Reader=Reader,World=World,script=script)):
        return base.worker(out,lua,port,jobs)


def seal(out,lua):
    with patch.object(base,'script',script):
        return base.seal(out,lua)
