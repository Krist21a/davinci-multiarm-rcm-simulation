"""One additional observed stroke and closed retrace in a dedicated stepped P1 simulation."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_adjustment_session as prior
from phase4_adjustment_session import live,first,check,arms,sync,at,lens
import phase4_second_bite_control as control

Base = live.Trial
ORDER = prior.ORDER+control.EXTRA
MODE = 'second_bite_work_review'
# Position, serial, step and permissible actuator at each one-shot boundary.
COMMANDS = ((7,16,281,'setGrip',.5),(8,17,284,'setToolPose',None),(9,18,299,'setGrip',0.),
            (10,18,307,'setToolPose',None),(11,18,322,'setToolPose',None),(12,18,337,'setToolPose',None))


def script():
    raw = prior.script()
    check(raw.count(b'and seq<=16)')==1,'unexpected WORK lens')
    return raw.replace(b'and seq<=16)',b'and seq<=20)')


def session(info,serial):
    check(serial in range(17,21),'unexpected additional WORK image')
    with patch.object(lens,'SHOTS',1):
        live.original.SESSION(info,1)


class Reader(prior.Reader):
    def capture(self,cam,stamp,role):
        if self.sequence<16:
            return super().capture(cam,stamp,role)
        check(16<=self.sequence<20 and self.count==4 and role=='work','additional capture out of order')
        with patch.multiple(lens,SHOTS=20,validate_session=session):
            raw,reply = lens.Retained.capture(self,cam,stamp,role)
        return live.original.entry.borrow.Fields(raw,self.buffers[role]),reply


class World(prior.World):
    authorization = None

    def call(self,name,*args):
        if not self.bitten or self.position<7 or name not in ('setToolPose','setGrip','setRCMTarget'):
            return super().call(name,*args)
        token,self.authorization = self.authorization,None
        check(7<=self.position<13 and token is not None and self.active is None and self.spent
              and self.advanced and self.truth.strict and not self.markers and not self.receiver.failed
              and self.permit is self.adjustment is self.next_permit is self.authorizer is None,
              'no second stroke permit')
        expected = COMMANDS[self.position-7]
        position,serial,step,verb,value = expected
        check(token==(expected,args,self.sim.getSimulationTime()) and name==verb and self.position==position
              and self.receiver.count==4 and self.receiver.sequence==serial and self.armed_verb==value
              and args[0]==self.index[self.cutter] and (len(args)==7 if value is None else args[1:]==(value,)),
              'expired or changed second stroke')
        self.position += 1
        return sync.monitor.Synchronous.call(self,name,*args)

    def tool_command(self,arm,q,n=15):
        if not self.bitten or self.position<7:
            return super().tool_command(arm,q,n)
        check(self.authorization is not None and self.position in (8,10,11,12) and
              arm==self.cutter and n==15,'unbound second motion')
        return first.cut.SimWorld.tool_command(self,arm,q,n)


def approach(frames,rows,station,model,limits):
    return dict(control.policy.approach(frames,rows,station,model,limits),start_q=rows[-1]['q'])


class Trial(prior.Trial):
    def handoff(self,data):
        data.update(adjustment=dict(issued=False,confirmed=False),follow=dict(actions=[],complete=False))
        Base.handoff(self,data)
        check(data['follow']['complete'],'unfinished second stroke')
        data.update(mode=MODE,state='SECOND_BITE_REVIEWED')

    def close_once(self):
        w,p,data = self.w,self.port,self.data
        station = self.batch['station']
        model,limits,protocol = first.reach.constants()
        settings = self.batch['binding']['settings']

        def confirm(plan,frames,rows,station,model):
            return control.policy.closed_start(data['observations']['settled'],plan,frames,rows,station,
                                               model,limits,protocol,settings)

        # Inherit the full first bite, both ECM visits and the guarded 15-step approach.
        with patch.multiple(live.path,plan=approach,confirm=confirm):
            Base.close_once(self)
        record = data['continuation']
        before = self.guard_next(265,14,6)
        check(before==record['after'] and record['confirmed'] and w.adjustment is None
              and self.open_interlock.veto.last.status=='BELOW_CERT'
              and self.open_interlock.veto.last.prefix==3 and self.open_interlock.veto.last.closures==1
              and list(data['hold'])==list(live.ORDER) and np.array_equal(p.q(),data['next_confirm']['q'])
              and all(v['timing']['functional'] for v in data['hold'].values()),'missing near support')
        self.phase('second_closed_start')
        plan = record['evidence']
        cmd = control.geo.array(plan['goal_q'],(6,))
        item = data['adjustment']
        stamp = w.sim.getSimulationTime()
        item.update(before=before,start=stamp,issued=True,proposal=plan)
        w.adjustment = ((w.index[w.cutter],*map(float,cmd)),stamp)
        try:
            first.cut.Trial.move(self,cmd,True)
        finally:
            w.adjustment = None
            item.update(end=w.sim.getSimulationTime(),steps=len(self.raw),after=arms(w))
        check(self.guard_next(280,14,7)==item['after'] and np.allclose(p.q(),cmd,rtol=0.,atol=1.e-6),
              'closed starting pose changed')
        self.observe_staged(0)
        w.steps(1)
        self.observe_staged(1)
        proof = data['follow']['proof'] = control.prepare(data,station,model,limits,protocol,settings)
        check(self.guard_next(281,16,7)==item['after'] and list(data['hold'])==list(prior.ORDER)
              and w.authorization is None and w.adjustment is None,'staged pose changed')
        item['confirmed'] = True
        self.command(0,.5)
        self.observe_extra(0,model)
        self.command(1,proof['end_q'])
        self.observe_extra(1,model)
        self.command(2,0.)
        for i,q in enumerate((proof['q'],record['plan']['goal_q'],record['plan']['start_q'])):
            self.command(3+i,q)
        self.observe_extra(2,model)
        w.steps(1)
        self.observe_extra(3,model)
        check(len(self.raw)==353 and p.closures==2 and p.closed() and w.position==13
              and np.allclose(p.q(),self.entry,rtol=0.,atol=1.e-6)
              and list(data['hold'])==list(ORDER) and all(data[k]['consumed'] for k in control.EXTRA)
              and all(data[k]['decision']['prefix']==5 for k in control.POST),'missing two-bite evidence')
        data['follow']['complete'] = True

    def guard(self,step,serial,position,closures,closed):
        w,p,data = self.w,self.port,self.data
        proof = data['follow']['proof']
        check(w.bitten and w.position==position and w.authorization is None and w.truth.strict
              and w.receiver.sequence==serial and w.receiver.count==4 and not w.receiver.failed
              and not w.markers and w.cam==proof['sensor'] and w.far==.30 and w.on_step==self.watch
              and len(self.raw)==step and abs(w.sim.getSimulationTime()-proof['stamp']-.05*(step-281))<1.e-7
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],atol=1.e-7,rtol=0.)
              and p.closures==closures and p.closed()==closed and p.safe(),'second stroke interlock')
        at(w.camera(),self.batch['station'])
        if closures==1:
            check(w.audit_plain()==self.r['post_plain'],'display changed before closure')
        else:
            live.first_review.grade.static(self.r['plain'],w.audit_plain())
        state = arms(w)
        check(all(state[a]==data['adjustment']['after'][a] for a in ('psm1','psm3')),
              'support arms changed')
        return state

    def command(self,i,value):
        w,p,data = self.w,self.port,self.data
        follow = data['follow']
        proof = follow['proof']
        spec = COMMANDS[i]
        pos,serial,step,name,verb = spec
        before = self.guard(step,serial,pos,1 if i<3 else 2,i not in (1,2))
        previous = data['adjustment'] if not i else follow['actions'][-1]
        check(len(follow['actions'])==i and before==previous['after'] and data['adjustment']['confirmed']
              and all(v['timing']['functional'] for v in data['hold'].values())
              and list(data['hold'])==list(ORDER[:serial-2]),'changed previous pose or support')
        if i in (1,2):
            row = data[control.OPEN[i-1]]
            check(row['consumed'] and row['stamp']==w.sim.getSimulationTime() and row['steps']==step
                  and row['decision']['digest']==row['digest'] and np.array_equal(row['q'],p.q())
                  and np.array_equal(row['jaws'],p.grip()),'stale open reading')
        expected = (.5,proof['end_q'],0.,proof['q'],data['continuation']['plan']['goal_q'],
                    data['continuation']['plan']['start_q'])[i]
        check(value==expected,'unplanned command')
        self.phase(('second_open','second_advance','second_cut','second_back','second_return','second_park')[i])
        stamp = w.sim.getSimulationTime()
        args = (w.index[w.cutter],*(map(float,value) if verb is None else [verb]))
        action = dict(start=stamp,before=before,position=pos,serial=serial,value=value,name=name)
        follow['actions'].append(action)
        w.authorization = (spec,args,stamp)
        try:
            if verb is None:
                first.cut.Trial.move(self,np.asarray(value),i!=1)
            else:
                first.cut.Trial.scissors(self,verb==.5)
        finally:
            w.authorization = None
            action.update(after=arms(w),steps=len(self.raw),end=w.sim.getSimulationTime())
        count = 3 if i==0 else 8 if i==2 else 15
        check(self.guard(step+count,serial,pos+1,1 if i<2 else 2,i>=2)==action['after'],
              'mismatched command receipt')
        if verb is not None:
            check(np.array_equal(before['psm2']['q'],p.q()),'moving jaws')
        self.sample('visual_follow_'+str(i),True)

    def observe_extra(self,index,model):
        w,p,data = self.w,self.port,self.data
        tag = control.EXTRA[index]
        step,serial = control.STEPS[index],16+index
        args = (8+index,1,False) if index<2 else (13,2,True)
        before = self.guard(step,serial,*args)
        start = perf_counter_ns()
        stamp,q,jaws = w.sim.getSimulationTime(),p.q().copy(),p.grip().copy()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            a,z,valid,pending = first.host.convert(pool,raw,draw)
            rgb,signature = pending.result()
            arrays = first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not v.flags.writeable for v in arrays),'changed optical buffer')
        self.open_images[tag] = arrays
        row = data[tag] = dict(stamp=stamp,q=q.tolist(),jaws=jaws.tolist(),steps=step,shutter=shutter,
                               digest=signature,lens=w.receiver.session,consumed=True)
        try:
            with patch.object(live,'ORDER',ORDER):
                self.verify_hold(tag,row,arrays)
            self.chart_eye.reset()
            frame = data['landmarks'][tag] = live.eyes.capture(self.chart_eye,arrays)
            seen = [v['digest'] for k,v in data.items() if k in ORDER and k!=tag]
            seen += [v['digest'] for v in data['observations'].values()]
            check(signature not in seen,'reused exposure')
            row['decision'] = control.inspect_image(row,frame,data['follow']['proof'],index,
                                                    self.batch['station'],model)
            check(self.guard(step,serial+1,*args)==before and stamp==w.sim.getSimulationTime(),
                  'pose moved during measurement')
        except Exception:
            row['consumed'] = False
            raise
        finally:
            row['elapsed_ms'] = (perf_counter_ns()-start)*1.e-6
            row['clock'] = live.clock.assess(row['consumed'],row['elapsed_ms'])
        self.sample('visual_'+tag,True)


def worker(out,lua,port,jobs):
    with patch.multiple(live,Trial=Trial,Reader=Reader,World=World,script=script):
        return live.worker(out,lua,port,jobs)


def seal(out,lua):
    with patch.object(live,'script',script):
        return live.seal(out,lua)
