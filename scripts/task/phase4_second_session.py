"""Live, single-use support and second-approach interlocks for a disposable stepped simulation."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_inward_review as prior
import run_phase4_first_review_v2 as first_review
from run_phase4_inward_review import first,check,at,sync,lens,gate,bind,original,RESIDENT
from run_phase4_entry_bind import arms
import phase4_hold_face as hold
from phase4_hold_face import source,io,SHAPE,CHOICE
import phase4_continuation_view as eyes
import phase4_second_approach as path
import phase4_stationary_clock as clock

EXTENSION = ('next_near','next_confirm')
ORDER = tuple(source.STEPS)+EXTENSION
CORE = RESIDENT.AFTER
OPEN = CORE.expose
CLOSED = original.entry.measured
SHUTTER = RESIDENT.script


def script():
    raw = SHUTTER()
    check(raw.count(b'and seq<=12)')==1,'unexpected WORK shutter')
    return raw.replace(b'and seq<=12)',b'and seq<=14)')


def functional(decision,ms):
    return clock.geometry(decision,ms)['functional']


class Permit:
    """An original open interlock remains single-use even if the readback fails."""
    def __init__(self,row):
        from copy import deepcopy
        self.bound,self.used = deepcopy(row),False

    def spend(self,row,stamp,steps,serial,sensor,q,jaws):
        fresh,self.used = not self.used,True
        check(fresh and row==self.bound and row['consumed'] is True and functional(row['decision'],row['ms'])
              and row['stamp']==stamp==row['shutter']['stamp'] and steps==row['steps']==195
              and serial==row['shutter']['serial']==10 and sensor==row['shutter']['sensor']
              and row['digest']==row['call']['result']['digest'] and bind.digest(row['digest'])
              and row['call']['result']['arrival'] is True and row['decision']['change_mm']<.05
              and np.array_equal(q,row['q']) and np.array_equal(jaws,row['jaws'])
              and np.allclose(jaws,.5,atol=1.e-6,rtol=0.),'expired closure proposal')
        return dict(digest=row['digest'],stamp=stamp,steps=steps,serial=serial,sensor=sensor,q=list(row['q']))


def session(info,serial):
    check(serial in (13,14),'unexpected second WORK serial')
    with patch.object(lens,'SHOTS',1):
        original.SESSION(info,1)


class Reader(prior.Reader):
    def capture(self,cam,stamp,role):
        if self.sequence<12:
            return super().capture(cam,stamp,role)
        check(self.sequence in (12,13) and self.count==4,'unexpected second WORK')
        with patch.multiple(lens,SHOTS=14,validate_session=session):
            raw,reply = lens.Retained.capture(self,cam,stamp,role)
        return original.entry.borrow.Fields(raw,self.buffers[role]),reply


class World(prior.World):
    next_permit = None

    def call(self,name,*args):
        if self.bitten and self.position>=5 and name in ('setToolPose','setRCMTarget','setGrip'):
            token,self.next_permit = self.next_permit,None
            check(name=='setToolPose' and self.position==5 and self.active is None and self.permit is None
                  and self.armed_verb is None and token is not None
                  and token==(args,self.sim.getSimulationTime()) and args[0]==self.index[self.cutter]
                  and not self.receiver.failed and self.receiver.sequence==12 and self.receiver.count==4
                  and self.spent and self.advanced and self.truth.strict and not self.markers,
                  'unexpected command after paired review')
            self.position += 1
            return sync.monitor.Synchronous.call(self,name,*args)
        return super().call(name,*args)

    def tool_command(self,arm,q,n=15):
        if self.bitten and self.position>=5:
            check(self.position==5 and self.next_permit is not None and arm==self.cutter and n==15,
                  'unbound closed second approach')
            return first.cut.SimWorld.tool_command(self,arm,q,n)
        return super().tool_command(arm,q,n)


@contextmanager
def instruments():
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),hold.warm(
            source.sensor.ADAPTER.v.optical.PY,hold.WORKER) as ask,eyes.channel(*first.archive.constants()) as eye:
        yield ask,eye


def measurement(ask,reference,arrays):
    start = perf_counter_ns()
    current = source.select(arrays[:2],source.axes(CHOICE))
    initial = current if reference is None else reference
    ids = [source.sensor.optics.fingerprint(a) for a in (initial,current)]
    reply = ask(CHOICE,(initial,current))
    check(reply['alignment']==CHOICE and (reply['current'] is None)==(reference is None)
          and (ids[0]==ids[1])==(reference is None),'wrong HOLD pair')
    record = reply if reference is None else reply['current']
    facts = source.sensor.visibility.inspect(record)
    ms = (perf_counter_ns()-start)*1.e-6
    return initial,dict(ids=ids,reply=reply,timing=clock.assess(bool(facts['good']),ms))


def closed(trial,stream,reader,rng,settings,tag,records,images):
    command = CLOSED(trial,stream,reader,rng,settings,tag,records,images)
    if tag in ORDER:
        trial.verify_hold(tag,records[tag],images[tag])
    return command


def opened(trial,model,rng,advanced=False):
    OPEN(trial,model,rng,advanced)
    key = 'advanced' if advanced else 'open'
    data,w,p = trial.data,trial.w,trial.port
    row = data[key]
    witness = clock.observation(row,key,data['opening']['ticket'],w.cam,p.q(),p.grip(),
                                w.sim.getSimulationTime(),len(trial.raw),data[key+'_guard'])
    data['functional_clocks'][key] = witness
    check(witness['functional'],'stationary geometry refused')
    trial.verify_hold(key,row,trial.open_images[key])


def corroborate(data):
    second,park = data['second'],data['park']
    verdict = second['verdict']
    check(data['pair']['accepted'] and data['pair']['committed'] and second['accepted']
          and second['stamp']==park['stamp'] and second['work']['digest']==park['digest']
          and second['work']['post_digest']==data['post']['digest']
          and verdict['status']=='BELOW_CERT' and verdict['prefix']==3 and verdict['closures']==1
          and list(verdict['token'])==[1,13] and second['wide']['action']=='BELOW_CERT'
          and second['narrow']['result']['decision']=='BELOW' and second['narrow']['result']['prefix']==3
          and list(data['hold'])==list(source.STEPS)
          and all(v['timing']['functional'] for v in data['hold'].values()),
          'missing second approach evidence')


class Trial(first_review.Trial):
    def handoff(self,data):
        self.reference = None
        data.update(hold={},landmarks={},functional_clocks={},continuation={})
        super().handoff(data)
        check(data['continuation'].get('confirmed') is True,'unconfirmed second approach')
        data.update(state='SECOND_APPROACH_HELD_FOR_SCORING',mode='second_approach_closed')

    def verify_hold(self,tag,row,arrays):
        records = self.data['hold']
        w,p = self.w,self.port
        check(len(records)<len(ORDER) and tag==ORDER[len(records)] and row['stamp']==w.sim.getSimulationTime()
              and row['shutter']['sensor']==w.cam and not w.receiver.failed
              and row['steps']==len(self.raw) and row['digest']==source.sensor.optics.fingerprint(arrays)
              and row['consumed'] and w.truth.strict and not w.markers and w.on_step==self.watch,
              'stale support input')
        before = arms(w)
        self.reference,event = measurement(self.ask_hold,self.reference,arrays)
        records[tag] = event
        if tag!='arrival':
            base = records['arrival']
            check(event['ids'][0]==base['ids'][0]
                  and all(event['reply'][key]==base['reply'][key] for key in ('facts','points','measurement')),
                  'HOLD reference changed')
        check(event['timing']['functional'],'visual support refused at '+tag)
        if tag in ('post','park',*EXTENSION):
            self.chart_eye.reset()
            obs = eyes.capture(self.chart_eye,arrays)
            self.data['landmarks'][tag] = obs
            check(obs['result']['digest']==row['digest'] and obs['result']['bound']
                  and obs['result']['jaw']=='closed','no fresh closed target')
        check(arms(w)==before and w.sim.getSimulationTime()==row['stamp'] and not w.receiver.failed
              and np.array_equal(p.q(),row['q']) and np.array_equal(p.grip(),row['jaws'])
              and p.safe(),'state changed during visual support check')

    def measure(self,i):
        super().measure(i)
        key = prior.review.EYES[i]
        self.verify_hold(key,self.data[key],self.open_images[key])

    def guard_next(self,step,sequence,position):
        w,p,data = self.w,self.port,self.data
        check(w.bitten and w.position==position and w.receiver.sequence==sequence and w.receiver.count==4
              and not w.receiver.failed and w.truth.strict and w.on_step==self.watch and not w.markers
              and w.far==.30 and w.cam==data['second']['sensor'] and w.audit_plain()==self.r['post_plain']
              and len(self.raw)==step and p.closures==1 and p.closed() and p.safe()
              and w.next_permit is w.permit is w.authorizer is None
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],rtol=0.,atol=1.e-7)
              and abs(w.sim.getSimulationTime()-data['park']['stamp']-.05*(step-249))<1.e-7,
              'second approach interlock')
        at(w.camera(),self.batch['station'])
        snapshot = arms(w)
        check(all(snapshot[a]==data['reverse'][-1]['after'][a] for a in ('psm1','psm3')),
              'support arm changed')
        return snapshot

    def observe_next(self,i):
        w,p,data = self.w,self.port,self.data
        tag = EXTENSION[i]
        previous = self.guard_next(264+i,12+i,6)
        start = perf_counter_ns()
        stamp = w.sim.getSimulationTime()
        q,jaws = p.q().copy(),p.grip().copy()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            a,z,valid,pending = first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            arrays = first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not a.flags.writeable for a in arrays),'changed camera buffer')
        self.open_images[tag] = arrays
        row = data[tag] = dict(stamp=stamp,steps=264+i,q=q.tolist(),jaws=jaws.tolist(),
                               shutter=shutter,lens=w.receiver.session,digest=digest,consumed=True)
        try:
            self.verify_hold(tag,row,arrays)
            check(self.guard_next(264+i,13+i,6)==previous,'near pose moved')
        except Exception:
            row['consumed'] = False
            raise
        finally:
            row['elapsed_ms'] = (perf_counter_ns()-start)*1.e-6
        self.sample('visual_'+tag,True)

    def close_once(self):
        super().close_once()
        w,p,data = self.w,self.port,self.data
        corroborate(data)
        check(self.open_interlock.veto.last.status=='BELOW_CERT'
              and self.open_interlock.veto.last.prefix==3 and self.open_interlock.veto.last.closures==1,
              'missing live optical verdict')
        self.phase('closed_second_approach')
        model,limits,_ = first.reach.constants()
        check(np.allclose(limits,p.limits(),rtol=0.,atol=1.e-7),'unexpected limits')
        record = data['continuation']
        record.update(issued=False,confirmed=False)
        before = self.guard_next(249,12,5)
        frames,rows = ([group[k] for k in ('post','park')] for group in (data['landmarks'],data))
        plan = path.plan(frames,rows,self.batch['station'],model,limits)
        cmd = np.asarray(plan['goal_q'])
        check(self.guard_next(249,12,5)==before==data['reverse'][-1]['after']
              and np.array_equal(p.q(),plan['start_q']) and not record['issued'],
              'stale second approach')
        now = w.sim.getSimulationTime()
        record.update(before=before,plan=plan,start=now,issued=True)
        w.next_permit = ((w.index[w.cutter],*map(float,cmd)),now)
        try:
            first.cut.Trial.move(self,cmd,True)
        finally:
            w.next_permit = None
            record.update(end=w.sim.getSimulationTime(),steps=len(self.raw),after=arms(w))
        check(self.guard_next(264,12,6)==record['after'] and np.allclose(p.q(),cmd,rtol=0.,atol=1.e-6),
              'second readback failed')
        self.observe_next(0)
        w.steps(1)
        self.observe_next(1)
        frames,rows = ([group[k] for k in EXTENSION] for group in (data['landmarks'],data))
        record['evidence'] = path.confirm(plan,frames,rows,self.batch['station'],model)
        check(self.guard_next(265,14,6)==record['after'],'moved after confirmation')
        record.update(confirmed=True)


def worker(out,lua,port,jobs):
    with (instruments() as (ask,eye),patch.multiple(Trial,ask_hold=staticmethod(ask),chart_eye=eye,create=True),
          patch.multiple(RESIDENT,World=World,Reader=Reader,script=script),patch.object(first_review,'Trial',Trial),
          patch.object(original.entry,'measured',closed),patch.object(CORE,'expose',opened),
          patch.object(prior.bite,'Permit',Permit),patch.object(gate,'valid',functional),
          patch.multiple(prior,OUT=out,LUA=lua)):
        return prior.worker(port,jobs)


def seal(out,lua):
    with patch.object(RESIDENT,'script',script),patch.multiple(prior,OUT=out,LUA=lua):
        return prior.seal()
