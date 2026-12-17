"""Single-use closed adjustment. Opening and stroke commands stay forbidden after the initial bite."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_second_session as live
from phase4_second_session import check,lens,first,sync,arms,path,at
import phase4_second_adjustment as gate

SHUTTER = live.script
TAGS = ('staged','staged_confirm')
ORDER = live.ORDER+TAGS


def script():
    raw = SHUTTER()
    check(raw.count(b'and seq<=14)')==1,'unexpected shutter')
    return raw.replace(b'and seq<=14)',b'and seq<=16)')


def session(info,serial):
    check(serial in (15,16),'unexpected adjusted WORK')
    with patch.object(lens,'SHOTS',1):
        live.original.SESSION(info,1)


class Reader(live.Reader):
    def capture(self,cam,stamp,role):
        if self.sequence<14:
            return super().capture(cam,stamp,role)
        check(self.sequence in (14,15) and self.count==4,'unexpected adjustment image')
        with patch.multiple(lens,SHOTS=16,validate_session=session):
            raw,reply = lens.Retained.capture(self,cam,stamp,role)
        return live.original.entry.borrow.Fields(raw,self.buffers[role]),reply


class World(live.World):
    adjustment = None

    def call(self,name,*args):
        if self.bitten and self.position>=6 and name in ('setToolPose','setRCMTarget','setGrip'):
            token,self.adjustment = self.adjustment,None
            check(name=='setToolPose' and self.position==6 and self.active is None and self.permit is None
                  and self.armed_verb is None and self.next_permit is None and self.authorizer is None
                  and token is not None and token==(args,self.sim.getSimulationTime())
                  and args[0]==self.index[self.cutter] and not self.receiver.failed
                  and self.receiver.sequence==14 and self.receiver.count==4
                  and self.spent and self.advanced and self.truth.strict and not self.markers,
                  'unexpected command after second approach')
            self.position += 1
            return sync.monitor.Synchronous.call(self,name,*args)
        return super().call(name,*args)

    def tool_command(self,arm,q,n=15):
        if self.bitten and self.position>=6:
            check(self.position==6 and self.adjustment is not None and arm==self.cutter and n==15,
                  'unbound closed adjustment')
            return first.cut.SimWorld.tool_command(self,arm,q,n)
        return super().tool_command(arm,q,n)


def propose(data,station,model,limits,protocol,settings):
    views = [data['landmarks'][k] for k in live.EXTENSION]
    rows = [data[k] for k in live.EXTENSION]
    record = data['continuation']
    check(record['issued'] and record['confirmed'] and record['steps']==264
          and list(data['hold'])==list(live.ORDER)
          and all(x['timing']['functional'] for x in data['hold'].values()),'incomplete near pair')
    result = gate.proposal(data['observations']['settled'],record['plan'],views,rows,
                           station,model,limits,protocol,settings)
    check(result['proof']==record['evidence'],'changed approach evidence')
    return result


def confirm(data,station,model):
    item = data['adjustment']
    paired = item['proposal']
    q = gate.command(paired)
    views = [data['landmarks'][k] for k in TAGS]
    rows = [data[k] for k in TAGS]
    previous = paired['proof']
    ref = gate.reference.reference(data['observations']['settled'],station)
    initial = data['continuation']['plan']
    check(all(k['consumed'] for k in rows) and item['issued'] and paired['reference']==ref['digest']
          and list(data['hold'])==list(ORDER) and all(x['timing']['functional'] for x in data['hold'].values())
          and not set(previous['digests']+initial['digests']).intersection(r['digest'] for r in rows),
          'missing staged support or repeated image')
    _,repeat = path.pair(views,rows,station,model)
    R,t = path.geo.orthogonal(station['cam_R']),path.geo.array(station['cam_t'],(3,))
    current = model.pose(q)
    facts = []
    for i,(frame,row) in enumerate(zip(views,rows,strict=True)):
        obs = path.reading(frame,row,R,t,model)
        u,v,front = obs['u'],obs['v'],obs['front']
        drift = path.distance(obs['target'],np.asarray(previous['target']))
        check(row['steps']==280+i and row['shutter']['serial']==15+i
              and row['shutter']['sensor']==ref['sensor'] and np.allclose(obs['q'],q,atol=1.e-6,rtol=0.)
              and abs(row['stamp']-data['next_confirm']['stamp']-.05*(15+i))<1.e-7
              and frame['result']['chart']['state']=='near' and drift<=.05 and
              max(path.direction_error(a,b) for a,b in zip((u,v),ref['axes'][:2],strict=True))<=2.,
              'closed adjustment target changed')
        seen = current.copy()
        seen[:,3] = obs['tip']
        for a,b in ((u,v),tuple(ref['axes'][:2])):
            for pose in (current,seen):
                check(path.stage.geometry(model,pose,front,a,b)['ok']
                      and path.stage.alignment(model,pose,front,a,b)['admissible'],'adjusted pose refused')
        facts.append(dict(digest=row['digest'],change_mm=drift,tip_mm=obs['encoder_mm']))
    return dict(repeat_mm=repeat,details=facts)


class Trial(live.Trial):
    def handoff(self,data):
        data['adjustment'] = dict(issued=False,confirmed=False)
        super().handoff(data)
        check(data['adjustment']['confirmed'],'unverified adjustment')
        data.update(state='ADJUSTMENT_HELD_FOR_SCORING',mode='second_adjustment_closed')

    def observe_staged(self,i):
        w,p,data = self.w,self.port,self.data
        key = TAGS[i]
        before = self.guard_next(280+i,14+i,7)
        start = perf_counter_ns()
        stamp = w.sim.getSimulationTime()
        q,jaws = p.q().copy(),p.grip().copy()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            a,z,valid,pending = first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            arrays = first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not v.flags.writeable for v in arrays),'changed pixels')
        self.open_images[key] = arrays
        row = data[key] = dict(stamp=stamp,steps=280+i,q=q.tolist(),jaws=jaws.tolist(),
                               shutter=shutter,lens=w.receiver.session,digest=digest,consumed=True)
        try:
            with patch.multiple(live,ORDER=ORDER,EXTENSION=live.EXTENSION+TAGS):
                self.verify_hold(key,row,arrays)
            check(self.guard_next(280+i,15+i,7)==before,'adjusted pose moved')
        except Exception:
            row['consumed'] = False
            raise
        finally:
            row['elapsed_ms'] = (perf_counter_ns()-start)*1.e-6
        self.sample('visual_'+key,True)

    def close_once(self):
        super().close_once()
        w,p,data = self.w,self.port,self.data
        station = self.batch['station']
        model,limits,protocol = first.reach.constants()
        before = self.guard_next(265,14,6)
        item = data['adjustment']
        check(before==data['continuation']['after'] and w.adjustment is None and p.closed()
              and not item['issued'] and np.allclose(p.limits(),limits,atol=1.e-7,rtol=0.),
              'unconfirmed closed position')
        proposal = item['proposal'] = propose(data,station,model,limits,protocol,self.batch['binding']['settings'])
        cmd = gate.command(proposal)
        check(self.guard_next(265,14,6)==before and np.array_equal(p.q(),data['next_confirm']['q'])
              and self.open_interlock.veto.last.prefix==3 and self.open_interlock.veto.last.closures==1
              and self.open_interlock.veto.last.status=='BELOW_CERT' and w.adjustment is None
              and p.safe() and not item['issued'],'stale closed adjustment')
        self.phase('closed_second_adjustment')
        stamp = w.sim.getSimulationTime()
        item.update(before=before,start=stamp,issued=True)
        w.adjustment = ((w.index[w.cutter],*map(float,cmd)),stamp)
        try:
            first.cut.Trial.move(self,cmd,True)
        finally:
            w.adjustment = None
            item.update(end=w.sim.getSimulationTime(),steps=len(self.raw),after=arms(w))
        check(self.guard_next(280,14,7)==item['after'] and np.allclose(p.q(),cmd,rtol=0.,atol=1.e-6),
              'adjusted position mismatch')
        self.observe_staged(0)
        w.steps(1)
        self.observe_staged(1)
        item['evidence'] = confirm(data,station,model)
        check(self.guard_next(281,16,7)==item['after'] and w.adjustment is None,'changed after inspection')
        item['confirmed'] = True


def worker(out,lua,port,jobs):
    with patch.multiple(live,Trial=Trial,Reader=Reader,World=World,script=script):
        return live.worker(out,lua,port,jobs)


def seal(out,lua):
    with patch.object(live,'script',script):
        return live.seal(out,lua)
