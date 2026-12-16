"""Fresh P1 simulation. Exactly one optical advance, no cutting or withdrawal."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_station_open as previous
from run_phase4_station_open import prior,entry,ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot
from run_phase4_first_open import (host,bind,live,old,sensor,lens,first,sync,KINDS,at,audit,
                                   stage,camera,receipt,gate)
import phase4_open_visible_entry_replay_v2 as transfer
import phase4_open_visible_entry as optical
import phase4_first_advance as path
import phase4_first_advance_audit as grade

ID = 'phase4_first_advance_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'c79775b8a4347ed2b94245d8220f895dba811931dc061c31c7c3f9a64fa57ade'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
MODE = 'visual_first_advance_only'
SCRIPT = entry.build.script
SESSION = lens.validate_session


def script():
    code = SCRIPT()
    for before,after in ((b'seq<=9)',b'seq<=10)'),
                         (b'if seq==1 then\n        assert(not active',
                          b'if seq==1 or seq==10 then\n        assert(not active'),
                         (b'if seq==9 then releaseWorkLens() end',b'if seq>=9 then releaseWorkLens() end')):
        check(code.count(before)==1,'unrecognized WORK capture')
        code = code.replace(before,after)
    return code


def session(info,serial):
    check(serial==10,'unexpected WORK restart')
    with patch.object(lens,'SHOTS',1):
        SESSION(info,1)


class Reader(entry.Reader):
    def capture(self,cam,stamp,role):
        if self.sequence<9:
            return super().capture(cam,stamp,role)
        check(self.sequence==9 and self.count==2,'extra exposure')
        with patch.multiple(lens,SHOTS=10,validate_session=session):
            return super().capture(cam,stamp,role)


class World(prior.World):
    """Consume a single optical pose ticket inside the actual guarded pose command."""
    stroke = None
    commit_pose = None
    advanced = False

    def call(self,name,*args):
        if self.spent and name=='setToolPose':
            ticket,self.commit_pose = self.commit_pose,None
            check(ticket is not None and not self.advanced and args==ticket[0]
                  and self.active is None and self.armed_verb is None,'unexpected tool target')
            self.advanced = True
            ticket[1]()
        return super().call(name,*args)

    def tool_command(self,arm,q,n=15):
        if not self.spent:
            return super().tool_command(arm,q,n)
        ticket,self.stroke = self.stroke,None
        check(ticket is not None and not self.advanced and self.commit_pose is None and n==15
              and arm==self.cutter and np.array_equal(q,ticket[0]),'no current optical target')
        self.commit_pose = ((self.index[arm],*map(float,q)),ticket[1])
        try:
            return first.cut.SimWorld.tool_command(self,arm,q,n)
        finally:
            self.commit_pose = None


class Interlock(gate.Interlock):
    veto = None

    def witness(self,veto,pair):
        result = super().witness(veto,pair)
        self.veto = veto
        return result


def read_pair(pipe,narrow,models,selection,entry,expose,guard):
    """expose returns immutable pixels and a receipt including time since sensor transfer."""
    gate = host.Veto(models,selection)
    pending = False
    entry.update(token=[0,4],accepted=False,committed=False,acquisition_ms=[])
    try:
        wide,meta = expose('wide')
        start = perf_counter_ns()
        mapped = bind.response.mapped(wide[0]),wide[1]
        entry['wide_hash'] = host.optics.fingerprint(mapped)
        pose = dict(R=np.asarray(entry['cam_R']),t=np.asarray(entry['cam_t']))
        row = host.wide_read(pipe,mapped,tuple(entry['token']),True,pose)
        pending = True
        one = perf_counter_ns()-start+sum(meta['parts_ns'][2:])
        row.update(ready_to_reply_ms=one*1.e-6,post_bite_mm=None)
        entry.update(wide=row,wide_digest=meta['digest'])
        entry['acquisition_ms'].append(meta['acquisition_ms'])
        guard()
        detail,meta = expose('narrow')
        start = perf_counter_ns()
        call = narrow.read(detail)
        two = perf_counter_ns()-start+sum(meta['parts_ns'][2:])
        call.update(ready_ms=two*1.e-6)
        entry.update(narrow=call,narrow_hash=meta['digest'],processing_ms=(one+two)*1.e-6)
        entry['acquisition_ms'].append(meta['acquisition_ms'])
        guard()
        verdict = bind.checked(gate,entry)
        check(verdict.status=='UNCUT' and gate.phase=='advance','missing first reference')
        pending = False
        check(pipe.request(dict(commit=True,tick=4,state='READ'))==dict(committed=True),'commit failed')
        entry.update(committed=True)
        guard()
        entry.update(accepted=True)
    except bind.fsm.Stop as exc:
        entry.update(refusal=str(exc))
    finally:
        if pending:
            check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),
                  'reference not discarded')
        # Retain only this live gate after the commit and the final stationary guard.
        if not entry['accepted']:
            gate.phase = 'stopped'


def registration():
    cfg = read(SPEC)
    protocol = transfer.plan()
    folder = HOME/transfer.ID
    verification = read(folder/'summary.json')
    batch = read(HOME/previous.ID/'registration.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149930 and cfg['n']==4
          and cfg['slots']==SLOTS and cfg['previous']==protocol['parent']==transfer.base.PIN
          and all(cfg[k]==batch['binding'][k] for k in ('camera','review','response','views','profile','build'))
          and cfg['entrance']==sha(folder/'summary.json') and read(folder/'start.json')==protocol
          and verification['passed'] and verification['verified']==verification['unchanged']==4
          and verification['lock']==sha(folder/'lock.json') and verification['scores']==sha(folder/'scores.json')
          and read(folder/'lock.json')==dict(start=sha(folder/'start.json'),
                                             predictions=sha(transfer.OUT/'predictions.json'))
          and lens.SHOTS==9 and not verification['authority'],'unverified prior projection')
    files = [SPEC,Path(__file__),Path(grade.__file__)]
    for key in ('summary','lock','scores','start'):
        f = folder/(key+'.json')
        check(sha(f)==sha(transfer.OUT/f.name),'changed projection archive')
        files.append(f)
    sources = protocol['sources'].copy()
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed advance code')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    batch.update(stage=ID,binding=cfg,acquisition_sources=sources,shutter=sha256(script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def inspect(row,last,ticket,station,model,limits,veto):
    previous.require_station(row['call']['result'])
    return path.propose(row,last,ticket,station,model,limits,veto)


def arrival(row,opened,station,model,review):
    obs,prior_obs = [a['call']['result'] for a in (row,opened)]
    plan = opened['decision']
    expected = plan['projection']['hypothetical_q']
    check(opened['consumed'] and gate.valid(plan,opened['ms']) and row['steps']==195
          and row['shutter']['serial']==10 and row['stamp']==row['shutter']['stamp']
          and row['shutter']['sensor']==opened['shutter']['sensor']
          and abs(row['stamp']-opened['stamp']-.75)<1.e-7
          and np.allclose(row['q'],expected,atol=1.e-6,rtol=0.)
          and row['jaws']==opened['jaws'] and row['call']['late'] is False
          and 0.<row['call']['ms']<=200. and row['digest']==obs['digest']
          and bind.digest(row['digest']) and row['digest'] not in review+[opened['digest']]
          and obs['bound'] is True and obs.get('observed') is True and obs.get('jaw')=='open'
          and 10<=obs['width']<=21 and obs['samples']>=220,'no current advanced reading')
    profiles = obs['profiles']
    check(set(profiles)=={'original','station'} and sum(v['valid'] for v in profiles.values())==1,
          'ambiguous advanced blade')
    R,t = path.geo.orthogonal(station['cam_R']),path.geo.array(station['cam_t'],(3,))
    tip = R@path.geo.array(obs['tip_m'],(3,))+t
    edge = path.distance(path.geo.array(obs['edge_m'],(3,)),prior_obs['edge_m'])
    pose = model.pose(path.geo.array(row['q'],(6,)))
    gap = path.distance(tip,pose[:,3])
    goal = path.distance(tip,plan['projection']['target_m'])
    travel = path.distance(tip,plan['tip'])
    check(max(edge,gap,goal)<=.40 and abs(travel-plan['projection']['travel_mm'])<=.40 and
          (tip-plan['tip'])@plan['v']>.0002,'unverified optical arrival')
    return dict(tip=tip.tolist(),encoder_mm=gap,entrance_mm=goal,edge_mm=edge,travel_mm=travel)


def expose(trial,model,rng,advanced=False):
    tag = 'advanced' if advanced else 'open'
    w,p,data = trial.w,trial.port,trial.data
    ticket = data['opening']['ticket']
    sim,sensor_id = w.sim,w.cam
    at(w.camera(),trial.batch['station'])
    event = data[tag+'_guard'] = dict(ordinary=sync.sample(w,p.safe,False),work=[])
    start = perf_counter_ns()
    stamp = sim.getSimulationTime()
    q,jaws = p.q().copy(),p.grip().copy()
    check(w.spent and not w.markers and not p.closed() and not p.closures and w.far==.30
          and w.audit_plain()==trial.r['plain'] and w.receiver.sequence==(9 if advanced else 8) and w.receiver.count==2
          and w.receiver.sim is sim and len(trial.raw)==(195 if advanced else gate.AT_OPEN)
          and np.allclose(q,data['stroke']['q'] if advanced else ticket['q'],atol=1.e-6,rtol=0.)
          and np.allclose(jaws,.5,atol=1.e-6,rtol=0.) and abs(stamp-ticket['stamp']-(.90 if advanced else .15))<1.e-7
          and sync.gate(w,p.safe,event['work'],event['ordinary']),'unverified open hold')
    initial = perf_counter_ns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        draw = first.host.Draw(pool,rng,'work')
        raw,shutter = w.receiver.capture(sensor_id,stamp,'work')
        captured = perf_counter_ns()
        a,z,valid,pending = first.host.convert(pool,raw,draw)
        rgb,digest = pending.result()
        arrays = first.host.packet.packet('work',(rgb,z,valid))
        check(a.result()[0] is rgb and all(not a.flags.writeable for a in arrays),'changed buffer')
    converted = perf_counter_ns()
    call = trial.open_reader.read(arrays)
    sensed = perf_counter_ns()
    row = data[tag] = dict(stamp=stamp,steps=len(trial.raw),q=q.tolist(),jaws=jaws.tolist(),
                              shutter=shutter,lens=w.receiver.session,digest=digest,call=call,
                              decision=None,consumed=False)
    trial.frames[tag] = arrays
    try:
        if advanced:
            row['decision'] = arrival(row,data['open'],trial.batch['station'],model,
                                      ticket['review']+ticket['exposures'])
        else:
            row['decision'] = inspect(row,data['observations']['settled'],ticket,trial.batch['station'],
                                      model,trial.limits,trial.interlock.veto)
    except (ValueError,bind.fsm.Stop) as exc:
        row['refusal'] = str(exc)
    solved = perf_counter_ns()
    check(w.receiver.sequence==(10 if advanced else 9) and not w.receiver.failed and not p.closures
          and not w.markers and sensor_id==w.cam and w.spent and not p.closed()
          and np.array_equal(p.q(),q) and np.array_equal(p.grip(),jaws) and sim.getSimulationTime()==stamp
          and np.allclose(w.target_of(w.view),trial.batch['binding']['camera'],atol=1.e-6,rtol=0.),
          'stale open image')
    final = perf_counter_ns()
    times = [start,initial,captured,converted,sensed,solved,final]
    row['parts_ns'] = [b-a for a,b in zip(times,times[1:])]
    row['ms'] = (final-start)*1.e-6
    row['consumed'] = gate.valid(row['decision'],row['ms'])
    if not row['consumed']:
        row.setdefault('refusal','late open image or changed tip')
    with w.truth.purpose('scoring'):
        data[tag+'_sidecar'] = dict(stamp=sim.getSimulationTime(),
            tcp=first.cut.grip.matrix(w,w.cutter+'_tcp').tolist())
    check(row['consumed'],row.get('refusal','unverified opening'))


class Trial(prior.Trial):
    def open_once(self,stream,interlock,unused,rng,model):
        with patch.object(prior,'open_frame',expose):
            super().open_once(stream,interlock,unused,rng,model)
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
            interlock.veto.phase = 'stopped'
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

    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        batch = read(w.args.out.parent/'registration.json')
        cfg = batch['closed_stage']
        pin = first.pairs.joint.digest(*zip(*self.raw),w.u,w.v,128)
        r.update(preload_sha256=pin,plain=w.audit_plain())
        check(pin==r['expected_preload'] and len(self.raw)==128 and p.ready() and p.safe()
              and not p.closures and r['plain']['skins']==[1196,144]
              and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0,
              'unverified P1 loading')
        seed = cfg['seed_base']+SLOTS.index(w.args.challenge)
        data.update(mode=MODE,authorized=False,closures=0,seed=seed,observations={},
                    confirmed=False,returned=False)
        model,limits,_ = first.reach.constants()
        check(np.allclose(limits,p.limits(),atol=1.e-7,rtol=0.),'unexpected joint limits')
        stream = old.control.Sequence(model,limits,batch['station'])
        images = {}
        camera = self.reader
        camera.reset()
        rng = np.random.default_rng(seed)
        w.on_step = self.watch
        self.batch,self.data,self.optical,self.frames = batch,data,[],{}
        data['guard_records'] = {}
        folder = w.args.out/'sweep'
        folder.mkdir()
        self.limits = limits
        self.interlock = interlock = Interlock()
        bind.reset(*self.channels[:2])
        self.open_reader.reset()
        try:
            self.phase('reference')
            with patch.dict(first.host.packet.VIEWS,entry.camera.VIEWS),patch.object(bind,'checked',interlock.witness):
                for tag in gate.PREFIX:
                    if tag in old.control.stage.DWELLS:
                        w.steps(1)
                    self.sample('visual_'+tag,True,0)
                    q = entry.measured(self,stream,camera,rng,cfg,tag,data['observations'],images)
                    if tag in gate.PREFIX[2:]:
                        with w.truth.purpose('scoring'):
                            data['scoring_sidecars'][tag] = dict(stamp=w.sim.getSimulationTime(),
                                tcp=first.cut.grip.matrix(w,w.cutter+'_tcp').tolist())
                    if tag in old.control.stage.MOVES:
                        check(q is not None and p.closed() and not p.closures,'unexpected motion')
                        if tag=='stage':
                            check(p.ready(),'not ready')
                            self.entry = q.copy()
                        if tag=='settled':
                            self.open_once(stream,interlock,q,rng,model)
                        else:
                            first.cut.Trial.move(self,q)
                    else:
                        check(q is None,'unexpected closed command')
            check(not p.closed() and not p.closures and p.safe() and data['open']['consumed']
                  and w.spent and w.advanced and w.receiver.sequence==10 and data['advanced']['consumed'],
                  'incomplete visual advance')
            data.update(state='ADVANCED_HELD_FOR_SCORING')
            self.phase('complete')
        finally:
            if interlock.veto is not None:
                interlock.veto.phase = 'stopped'
            w.on_step = None
            data.update(closures=p.closures,closed=p.closed(),ready=p.ready(),spent=w.spent)
            data['restored'] = w.sim.callScriptFunction('releaseWorkLens',w.receiver.script)
            check(data['restored'] is True,'failed to restore lens')
            for tag,(rgb,z,valid) in images.items():
                path = w.args.out/(tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,rgb=rgb,depth=z,valid=valid)
                data['captures'][tag] = dict(sha256=sha(path),stamp=data['observations'][tag]['stamp'])
            for tag,pixels in self.frames.items():
                path = w.args.out/(tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,**dict(zip(('rgb','depth','valid'),pixels,strict=True)))
                data[tag]['sha256'] = sha(path)
            for meta,arrays in self.optical:
                start = perf_counter_ns()
                file = folder/meta['file']
                with file.open('xb') as f:
                    np.savez(f,rgb=arrays[0],depth=arrays[1],valid=arrays[2])
                meta.update(sha256=sha(file),store_ms=(perf_counter_ns()-start)*1.e-6)
            data['station_audit'] = entry.previous.station(w.camera())


def worker(port,jobs):
    with (patch.multiple(prior,Trial=Trial,World=World,optical=optical,OUT=OUT,LUA=LUA),
          patch.object(entry.build,'script',script),patch.object(entry,'Reader',Reader),
          patch.object(bind,'read_pair',read_pair)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA),patch.object(entry.build,'script',script):
        return prior.seal()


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
