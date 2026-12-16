"""First stationary scissor opening from fresh visual evidence, in simulation only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_entry_window as entry
from run_phase4_entry_window import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,host,bind,
                                     live,old,sensor,lens,first,sync,KINDS,at,audit,stage,camera,receipt)
import phase4_open_window as optical
import phase4_first_open as gate
import phase4_first_open_audit as grade

ID = 'phase4_first_open_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'e8bc54b8cae2421ad864acfeeb757a65e4cc5b3c938d147290c9722635d51fd4'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
PRIOR = HOME/entry.ID
OPTICS = HOME/'phase4_open_window_v1'
MODE = 'visual_first_open_only'


def registration():
    cfg = read(SPEC)
    batch = entry.registration()
    previous = read(PRIOR/'audit/summary.json')
    optical_report = read(OPTICS/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149910
          and cfg['slots']==SLOTS and cfg['n']==4 and batch==read(PRIOR/'registration.json')
          and all(cfg[k]==batch['binding'][k] for k in ('camera','review','views','build','response','window','wide_test'))
          and cfg['previous']==sha(PRIOR/'audit/summary.json') and not previous['passed']
          and previous['motion']['static_passed']==2 and previous['motion']['completed']==1
          and previous['physical']==sha(PRIOR/'lock.json') and previous['lock']==sha(PRIOR/'audit/lock.json')
          and previous['scores']==sha(PRIOR/'audit/scores.json')
          and cfg['optics']==sha(OPTICS/'summary.json') and optical_report['passed']
          and optical_report['within']==32 and optical_report['closed']==126
          and optical_report['lock']==sha(OPTICS/'lock.json')
          and optical_report['scores']==sha(OPTICS/'scores.json')
          and read(OPTICS/'lock.json')['start']==sha(OPTICS/'start.json')
          and read(OPTICS/'lock.json')['predictions']==sha(DATA/OPTICS.name/'predictions.json')
          and gate.AT_OPEN==180 and lens.SHOTS==9 and first.pairs.screen is first.interface.base.UNCUT,
          'unverified closed or optical evidence')
    files = []
    for folder,raw,names in [
        (PRIOR,entry.OUT,['registration','lock','audit/start','audit/lock','audit/summary','audit/scores']),
        (OPTICS,DATA/OPTICS.name,['start','lock','summary','scores'])]:
        for name in names:
            path = folder/(name+'.json')
            check(sha(path)==sha(raw/(name+'.json')),'changed archive')
            files.append(path)
    files += [SPEC,Path(__file__),Path(gate.__file__),Path(optical.__file__),Path(grade.__file__)]
    sources = batch['acquisition_sources']
    sources.update(read(OPTICS/'start.json')['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'source changed')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


class World(sync.monitor.Synchronous,first.pairs.plain.PlainWorld):
    """Dedicated native guarded world. No cutter verb before the single live handoff."""
    opening = None
    spent = False

    def call(self,name,*args):
        if self.spent:
            check(name not in ('setGrip','homeRCM','setRCMTarget','setToolTarget'),
                  'no arm commands after opening')
        if name=='setGrip' and args[0]==self.index[self.cutter]:
            verify,self.opening = self.opening,None
            check(not self.spent and verify is not None and self.armed_verb==.5
                  and args==(self.index[self.cutter],.5) and self.active is None,
                  'unscheduled scissor verb')
            self.spent = True
            verify()
        return super().call(name,*args)

    def tool_command(self,*args,**kwargs):
        check(not self.spent,'motion after stationary opening')
        return super().tool_command(*args,**kwargs)

    def command(self,*args,**kwargs):
        check(not self.spent,'motion after stationary opening')
        return super().command(*args,**kwargs)


def open_frame(trial,model,rng):
    w,p,data = trial.w,trial.port,trial.data
    ticket = data['opening']['ticket']
    sim,sensor_id = w.sim,w.cam
    at(w.camera(),trial.batch['station'])
    event = data['open_guard'] = dict(ordinary=sync.sample(w,p.safe,False),work=[])
    start = perf_counter_ns()
    stamp = sim.getSimulationTime()
    q,jaws = p.q().copy(),p.grip().copy()
    check(w.spent and not w.markers and not p.closed() and not p.closures and w.far==.30
          and w.audit_plain()==trial.r['plain'] and w.receiver.sequence==8 and w.receiver.count==2
          and w.receiver.sim is sim and len(trial.raw)==gate.AT_OPEN and np.array_equal(q,ticket['q'])
          and np.allclose(jaws,.5,atol=1.e-6,rtol=0.) and abs(stamp-ticket['stamp']-.15)<1.e-7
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
    row = data['open'] = dict(stamp=stamp,steps=len(trial.raw),q=q.tolist(),jaws=jaws.tolist(),
                              shutter=shutter,lens=w.receiver.session,digest=digest,call=call,
                              decision=None,consumed=False)
    trial.open_pixels = arrays
    try:
        target = data['observations']['settled']['decision']['entrance']
        row['decision'] = gate.inspect(row,ticket,target,model,trial.batch['station'])
    except ValueError as exc:
        row['refusal'] = str(exc)
    solved = perf_counter_ns()
    check(w.receiver.sequence==lens.SHOTS and not w.receiver.failed and not p.closures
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
        data['open_sidecar'] = dict(stamp=sim.getSimulationTime(),
            tcp=first.cut.grip.matrix(w,w.cutter+'_tcp').tolist())
    check(row['consumed'],row.get('refusal','unverified opening'))


class Trial(first.pairs.joint.JointTrial):
    def open_once(self,stream,interlock,unused,rng,model):
        w,p,data = self.w,self.port,self.data
        check(w.cutter=='psm2' and not w.spent and w.opening is None and p.safe() and not p.closures
              and p.closed() and np.array_equal(unused,self.entry) and len(self.raw)==177
              and w.receiver.sequence==8 and not w.receiver.failed and w.receiver.count==2
              and w.audit_plain()==self.r['plain'],'unverified opening start')
        live.check_camera(w.camera(),data['pair']['returned'])
        ticket = interlock.take(data['pair'],data['observations'],w.sim.getSimulationTime(),p.q(),stream,unused)
        item = data['opening'] = dict(ticket=ticket,issued=False,before=entry.previous.arms(w))

        def verify():
            check(not item['issued'] and w.sim.getSimulationTime()==ticket['stamp']
                  and w.receiver.sequence==ticket['serial'] and not w.receiver.failed
                  and w.receiver.count==2 and w.cam==data['pair']['sensor']
                  and w.truth.strict and not w.markers and len(self.raw)==ticket['steps']
                  and not p.closures and p.closed() and np.array_equal(p.q(),ticket['q'])
                  and entry.previous.arms(w)==item['before'],'expired opening')
            item.update(issued=True,value=.5)

        w.opening = verify
        try:
            first.cut.Trial.scissors(self,True)
        finally:
            w.opening = None
            item.update(after=entry.previous.arms(w),stamp=w.sim.getSimulationTime(),steps=len(self.raw))
        gate.stationary(item['before'],item['after'])
        check(item['issued'] and w.spent and item['steps']==gate.AT_OPEN and not p.closures
              and np.array_equal(self.initial,self.sample('visual_open',True,0)),'opening damage')
        open_frame(self,model,rng)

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
        self.batch,self.data,self.optical,self.open_pixels = batch,data,[],None
        data['guard_records'] = {}
        folder = w.args.out/'sweep'
        folder.mkdir()
        interlock = gate.Interlock()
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
                  and w.spent and w.receiver.sequence==9,'incomplete stationary measurement')
            data.update(state='OPEN_HELD_FOR_SCORING')
            self.phase('complete')
        finally:
            w.on_step = None
            data.update(closures=p.closures,closed=p.closed(),ready=p.ready(),spent=w.spent)
            data['restored'] = w.sim.callScriptFunction('releaseWorkLens',w.receiver.script)
            check(data['restored'] is True,'failed to restore lens')
            for tag,(rgb,z,valid) in images.items():
                path = w.args.out/(tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,rgb=rgb,depth=z,valid=valid)
                data['captures'][tag] = dict(sha256=sha(path),stamp=data['observations'][tag]['stamp'])
            if self.open_pixels is not None:
                path = w.args.out/'open.npz'
                with path.open('xb') as f:
                    np.savez_compressed(f,**dict(zip(('rgb','depth','valid'),self.open_pixels,strict=True)))
                data['open']['sha256'] = sha(path)
            for meta,arrays in self.optical:
                start = perf_counter_ns()
                file = folder/meta['file']
                with file.open('xb') as f:
                    np.savez(f,rgb=arrays[0],depth=arrays[1],valid=arrays[2])
                meta.update(sha256=sha(file),store_ms=(perf_counter_ns()-start)*1.e-6)
            data['station_audit'] = entry.previous.station(w.camera())


def worker(port,jobs):
    with (optical.channel(first.archive.constants()) as camera_reader,
          patch.object(Trial,'open_reader',camera_reader,create=True),
          patch.object(sync,'World',World),patch.multiple(entry,Trial=Trial,OUT=OUT,LUA=LUA)):
        return entry.worker(port,jobs)


def seal():
    with patch.multiple(entry,OUT=OUT,LUA=LUA):
        files = entry.seal()
    for n in SLOTS:
        for path in sorted((OUT/n).glob('*.npz')):
            files[path.relative_to(OUT).as_posix()] = sha(path)
    return files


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
