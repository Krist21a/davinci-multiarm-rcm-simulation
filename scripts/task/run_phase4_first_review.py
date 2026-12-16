"""Disposable P1 experiment through the first post-bite paired review. No second stroke."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_first_bite as previous
from run_phase4_first_bite import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,camera,receipt,gate,entry,inspect,session,original,bite,arrival,optical)
from run_phase4_first_advance import prior,path
from run_phase4_entry_bind import arms,station
import phase4_first_review as review
import phase4_first_review_audit as grade

ID = 'phase4_first_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'd3ccf4be80feac9a6f07b1f1363bd1bd7004744e99038c6772a9abc2bf5c1652'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
MODE = 'closed_first_review_only'
SCRIPT = original.script
STATIONARY_OPEN = prior.Trial.open_once
expose = previous.previous.expose


def script():
    code = SCRIPT()
    for old,new in ((b'seq<=10)',b'seq<=12)'),
                    (b'if seq==1 or seq==10 then',b'if seq==1 or seq>=10 then'),
                    (b'local required = {3,3}',b'local required = {3,3,12,12}'),
                    (b'local paired = seq==2',b'local paired = seq%2==0'),
                    (b'seq==2 and detail or wide',b'paired and detail or wide'),
                    (b'assert((active and active.cam==cam and same(before,working)))',
                     b'assert((seq<=2 and active and active.cam==cam and same(before,working)) '
                     b'or (seq>=3 and not active and same(before,normal)))')):
        check(code.count(old)==1,'unexpected shutter source')
        code = code.replace(old,new)
    return code


def registration():
    cfg = read(SPEC)
    batch = previous.registration()
    folder = HOME/previous.ID
    summary = read(folder/'audit/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149960 and cfg['n']==4
          and cfg['previous']==previous.PIN and read(folder/'registration.json')==batch
          and all(cfg[k]==batch['binding'][k] for k in ('slots','camera','review','views','profile','build','response'))
          and cfg['bite']==sha(folder/'audit/summary.json') and summary['verified_bites']==4
          and summary['bite_passed'] and summary['physical']==sha(folder/'lock.json')
          and summary['lock']==sha(folder/'audit/lock.json') and summary['scores']==sha(folder/'audit/scores.json'),
          'missing or different bite study')
    files = [SPEC,Path(__file__),Path(review.__file__),Path(review.gauge.__file__),Path(grade.__file__)]
    for name in ('registration','lock','audit/start','audit/lock','audit/summary','audit/scores'):
        item = folder/(name+'.json')
        check(sha(item)==sha(previous.OUT/item.relative_to(folder)),'different first bite archive')
        files.append(item)
    sources = batch['acquisition_sources']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    batch.update(stage=ID,binding=cfg,shutter=sha256(script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def single_session(info,serial):
    check(serial in (11,12),'unexpected post-bite lens')
    with patch.object(lens,'SHOTS',1):
        original.SESSION(info,1)


def post_receipt(reply,sensor_id,stamp,seq):
    check(type(seq) is int and seq in (3,4),'invalid pair order')
    w,h,deg = camera.VIEWS[KINDS[seq-3]]
    check(set(reply)=={'sensor','serial','stamp','work','before','during','after','seconds'}
          and all(type(reply[k]) is int for k in ('serial','sensor','work'))
          and reply['sensor']==sensor_id and reply['serial']==seq and reply['stamp']==stamp
          and reply['work']==12 and first.shutter.matches(reply['before'],lens.NORMAL)
          and first.shutter.matches(reply['after'],lens.NORMAL)
          and first.shutter.matches(reply['during'],dict(width=w,height=h,angle=math.radians(deg),omit=True))
          and set(reply['seconds'])==set(entry.previous.camera.CLOCKS)
          and all(type(v) in (int,float) and math.isfinite(v) and v>=0. for v in reply['seconds'].values()),
          'unbound REVIEW shutter')


class Reader(original.Reader):
    def capture(self,cam,stamp,role):
        if self.sequence<10:
            return super().capture(cam,stamp,role)
        check(self.sequence in (10,11) and self.count==2,'unexpected post-bite WORK')
        with patch.multiple(lens,SHOTS=12,validate_session=single_session):
            raw,reply = lens.Retained.capture(self,cam,stamp,role)
        return entry.borrow.Fields(raw,self.buffers[role]),reply

    def auxiliary(self,cam,stamp,tag,index,kind):
        if self.count<2:
            return super().auxiliary(cam,stamp,tag,index,kind)
        check(not self.failed,'previous exposure failed')
        self.failed = True
        check(self.sequence==12 and self.stamp==stamp and cam==self.sensor and self.count in (2,3)
              and (tag,index,kind)==('park',1,KINDS[self.count-2]),'out-of-order second review')
        w,h,_ = camera.VIEWS[kind]
        page = self.buffers[kind]
        key,nonce = page.request()
        seq = self.count+1
        reply = self.sim.callScriptFunction('roleCapture',self.script,cam,stamp,key,nonce,seq)
        post_receipt(reply,cam,stamp,seq)
        raw = page.receive()
        check(len(raw[0])==3*w*h and len(raw[1])==4*w*h and self.sim.getSimulationTime()==stamp,
              'invalid second REVIEW payload')
        self.count,self.failed = seq,False
        return raw,reply


class World(previous.World):
    """Consume only the ordered reverse poses, then the two ECM targets at a frozen simulation instant."""
    permit = None
    position = 0

    def call(self,name,*args):
        if self.bitten and name in ('setToolPose','setRCMTarget'):
            ticket,self.permit = self.permit,None
            check(ticket is not None and self.spent and self.advanced and self.active is None
                  and self.armed_verb is None and ticket==(self.position,name,args,self.sim.getSimulationTime())
                  and 0<=self.position<5 and (name=='setToolPose')==(self.position<3)
                  and args[0]==self.index[self.cutter if self.position<3 else self.view],
                  'unexpected motion after first bite')
            self.position += 1
            return sync.monitor.Synchronous.call(self,name,*args)
        return super().call(name,*args)

    def tool_command(self,arm,q,n=15):
        if not self.bitten:
            return super().tool_command(arm,q,n)
        check(arm==self.cutter and n==15 and self.permit is not None,'unbound reverse move')
        return first.cut.SimWorld.tool_command(self,arm,q,n)

    def camera_only(self,pose,index,stamp):
        check(self.bitten and self.position==index and index in (3,4) and self.permit is None
              and self.receiver.sequence==12 and self.sim.getSimulationTime()==stamp,'unexpected ECM move')
        self.permit = (index,'setRCMTarget',(self.index[self.view],*map(float,pose)),stamp)
        try:
            check(first.cut.SimWorld.command(self,self.view,*pose,n=0),'ECM refused')
        finally:
            self.permit = None
        check(self.position==index+1 and self.sim.getSimulationTime()==stamp,'moved during ECM visit')


def visit(trial):
    started = perf_counter_ns()
    w,p,data = trial.w,trial.port,trial.data
    work = review.witness(data)
    stamp = work['stamp']
    pair = data['second'] = dict(work=work,stamp=stamp,sensor=w.cam,pose=trial.batch['binding']['review'],
                                 frames={},guards=[],accepted=False)
    home = trial.batch['binding']['camera']

    def guard(pose,target):
        actual = w.camera()
        snapshot = arms(w)
        check(snapshot==data['reverse'][-1]['after'],'arm or jaw moved')
        at(actual,target)
        check(w.sim.getSimulationTime()==stamp and not w.markers and w.far==.30
              and p.closures==1 and p.closed() and np.array_equal(p.q(),work['q'])
              and np.array_equal(p.grip(),work['jaws']) and w.cam==work['sensor']
              and w.receiver.sequence==12 and not w.receiver.failed and len(trial.raw)==249
              and w.audit_plain()==trial.r['plain'] and w.on_step==trial.watch and w.truth.strict
              and np.allclose(w.target_of(w.view),pose,rtol=0.,atol=1.e-7),'unbound post-bite station')
        sample = sync.sample(w,p.safe,True)
        check(sample['stamp']==stamp,'stale review guard')
        pair['guards'].append(dict(pose=pose,actual=station(actual),sample=sample,arms=snapshot))
        return actual

    def still():
        measured = guard(pair['pose'],pair)
        entry.live.check_camera(measured,pair)
        check(pair['guards'][-1]['sample']['digest']==pair['guards'][1]['sample']['digest'],
              'changed safety readings between lenses')

    def capture(kind):
        arrays,meta = entry.borrow.expose(w,'park',1,kind,stamp,data['seed'])
        pair['frames'][kind] = meta
        trial.optical.append((meta,arrays))
        return arrays,meta

    data['before_review'] = station(guard(home,trial.batch['station']))
    w.camera_only(pair['pose'],3,stamp)
    try:
        pair.update(station(guard(pair['pose'],trial.batch['review'])))
        review.read_pair(*trial.channels[:2],trial.open_interlock.veto,pair,capture,still,
                         lambda:review.witness(data))
    finally:
        w.camera_only(home,4,stamp)
        pair['returned'] = station(guard(home,trial.batch['station']))
        pair['elapsed_ms'] = (perf_counter_ns()-started)*1.e-6
    check(pair['accepted'] and w.receiver.count==4,pair.get('refusal','second review refused'))


class Trial(previous.Trial):
    def handoff(self,data):
        self.gauge_reader.reset()
        original_read = self.reader.read

        def combined(arrays):
            result = original_read(arrays)
            if self.w.receiver.sequence==3:
                check('anchor' not in data,'repeated reference')
                data['anchor'] = self.gauge_reader.read(arrays)
            return result

        try:
            with patch.object(self.reader,'read',combined):
                super().handoff(data)
            data['state'] = 'FIRST_REVIEW_HELD_FOR_SCORING'
        except bind.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        finally:
            data['mode'] = MODE

    def open_once(self,stream,interlock,unused,rng,model):
        self.gauge = review.reference(self.data['observations']['arrival'],self.data['anchor'])
        self.park_rng = rng
        with patch.object(prior,'open_frame',expose):
            STATIONARY_OPEN(self,stream,interlock,unused,rng,model)
        w,p,data = self.w,self.port,self.data
        row = data['open']
        command = path.geo.array(row['decision']['projection']['hypothetical_q'],(6,)).copy()
        item = data['stroke'] = dict(q=command.tolist(),issued=False,before=entry.previous.arms(w),
                                     digest=row['digest'],stamp=row['stamp'])

        def verify():
            check(not item['issued'] and w.sim.getSimulationTime()==row['stamp']
                  and w.receiver.sequence==9 and not w.receiver.failed and w.receiver.count==2
                  and row['consumed'] and gate.valid(row['decision'],row['ms'])
                  and w.cam==row['shutter']['sensor'] and w.spent and w.advanced and w.truth.strict
                  and interlock.used and interlock.veto.phase=='review' and not w.markers
                  and len(self.raw)==180 and not p.closures and not p.closed()
                  and np.array_equal(p.q(),row['q']) and np.array_equal(p.grip(),row['jaws'])
                  and entry.previous.arms(w)==item['before']
                  and row['digest']==item['digest']==row['call']['result']['digest']
                  and row['decision']['projection']['hypothetical_q']==item['q'],'expired advance')
            item.update(issued=True)

        w.stroke = (command.copy(),verify)
        try:
            first.cut.Trial.move(self,command,False)
        finally:
            w.stroke = None
            item.update(after=entry.previous.arms(w),end=w.sim.getSimulationTime(),steps=len(self.raw))
        check(item['issued'] and w.advanced and item['steps']==195 and not p.closures
              and all(item['before'][k]==item['after'][k] for k in ('psm1','psm3'))
              and np.array_equal(self.initial,self.sample('visual_advanced',True,0)),'advance damage or drift')
        expose(self,model,rng,True)

    def close_once(self):
        w,p,data = self.w,self.port,self.data
        row = data['advanced']
        review.after_open(self.gauge,row)
        permit = bite.Permit(row)
        check(not w.bitten and not p.closed() and not p.closures and w.advanced and p.safe()
              and self.open_interlock.used and self.open_interlock.veto.phase=='review'
              and data['stroke']['issued'] and data['stroke']['end']==row['stamp']
              and data['stroke']['after']==entry.previous.arms(w)
              and data['pair']['committed'] and data['pair']['accepted'] and w.authorizer is None,
              'incomplete optical advance')
        item = data['bite'] = dict(before=entry.previous.arms(w),issued=False)

        def verify():
            check(w.truth.strict and not w.markers and w.far==.30 and w.audit_plain()==self.r['plain']
                  and not item['issued'] and not p.closures and not p.closed() and w.bitten
                  and w.receiver.count==2 and not w.receiver.failed and w.cam==data['pair']['sensor']
                  and entry.previous.arms(w)==item['before'] and w.on_step==self.watch
                  and gate.valid(row['decision'],row['ms']) and row['consumed'],'changed pre-bite hold')
            at(w.camera(),self.batch['station'])
            ticket = permit.spend(row,w.sim.getSimulationTime(),len(self.raw),w.receiver.sequence,
                                  w.cam,p.q(),p.grip())
            item.update(ticket=ticket,issued=True,value=0.)

        w.authorizer = verify
        try:
            first.cut.Trial.scissors(self,False)
        finally:
            w.authorizer = None
            item.update(after=entry.previous.arms(w),stamp=w.sim.getSimulationTime(),steps=len(self.raw))
        check(item['issued'] and permit.used and w.bitten and p.closed() and p.closures==1
              and len(self.raw)==203 and abs(item['stamp']-row['stamp']-.40)<1.e-7
              and np.array_equal(p.q(),row['q']) and all(item['after'][k]==item['before'][k] for k in
                  ('psm1','psm3')) and w.receiver.sequence==10 and not w.receiver.failed,'nonstationary closure')
        # Existing mechanical interlocks may stop the experiment. No structural
        # observation supplies a target, a continuation or a success decision.
        self.sample('visual_bite',True)
        self.return_closed()
        self.phase('post_work')
        self.measure(0)
        w.steps(1)
        self.measure(1)
        self.phase('post_review')
        with patch.dict(first.host.packet.VIEWS,entry.camera.VIEWS):
            visit(self)

    def return_closed(self):
        w,p,data = self.w,self.port,self.data
        self.phase('closed_retrace')
        data['reverse'] = []
        before = data['bite']['after']
        for i,q in enumerate(review.reverse(data['observations'],self.r['moves'])):
            stamp = w.sim.getSimulationTime()
            check(w.position==i and w.permit is None and w.on_step==self.watch
                  and w.truth.strict and not w.markers and w.audit_plain()==self.r['plain']
                  and p.closed() and p.closures==1 and arms(w)==before and w.cam==data['pair']['sensor']
                  and w.receiver.sequence==10 and w.receiver.count==2 and not w.receiver.failed
                  and len(self.raw)==203+15*i and abs(stamp-data['bite']['stamp']-.75*i)<1.e-7,
                  'stale closed trail')
            at(w.camera(),self.batch['station'])
            w.permit = (i,'setToolPose',(w.index[w.cutter],*map(float,q)),stamp)
            try:
                first.cut.Trial.move(self,q,True)
            finally:
                w.permit = None
            after = arms(w)
            end = w.sim.getSimulationTime()
            check(w.position==i+1 and p.closed() and p.closures==1 and len(self.raw)==218+15*i
                  and abs(end-stamp-.75)<1.e-7 and all(before[k]==after[k] for k in ('psm1','psm3'))
                  and np.allclose(after['psm2']['joints'],0.,atol=1.e-6,rtol=0.),'unverified retrace')
            data['reverse'].append(dict(q=q.tolist(),before=before,after=after,start=stamp,end=end,
                                        steps=len(self.raw)))
            before = after
            self.sample('visual_retrace_'+str(i),True)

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
        row['consumed'] = row['mm'] is not None and row['ms']<=200.
        check(row['consumed'],row.get('refusal','late post-bite image'))


def worker(port,jobs):
    with (review.gauge.channel(*first.archive.constants(),True) as reader,
          patch.object(Trial,'gauge_reader',reader,create=True),
          patch.multiple(original,Trial=Trial,World=World,expose=expose,arrival=arrival,Reader=Reader,
                         optical=optical,OUT=OUT,LUA=LUA,script=script)):
        return original.worker(port,jobs)


def seal():
    with patch.multiple(original,OUT=OUT,LUA=LUA,script=script):
        return original.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        grade.predict(exp,args.predict)
    elif args.score:
        grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
