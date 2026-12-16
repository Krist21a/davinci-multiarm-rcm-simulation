"""A separate optical frame buffer for the single guarded simulated advance."""
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import run_phase4_first_advance as original
from run_phase4_first_advance import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
    bind,old,sensor,lens,first,sync,KINDS,at,camera,receipt,gate,entry,grade,inspect,arrival,
    Interlock,session,MODE,World,optical,transfer)

ID = 'phase4_first_advance_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '25d3132ad7a3c224b314e33880b5bfec55fb2f42861f62b718a2748da340b3d4'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
EXPOSE = original.expose


def interruption(pin):
    root = original.OUT
    check(sha(root/'registration.json')==pin and not (root/'lock.json').exists()
          and read(root/'outcomes.json')==dict.fromkeys(SLOTS,'infrastructure_error'),
          'unexpected interruption')
    results = {}
    for name in SLOTS:
        folder = root/name
        r,log = read(folder/'result.json'),read(folder/'run.json')
        check(r['outcome']=='infrastructure_error' and r['dedicated']['exited'] and r['dedicated']['ports_free']
              and r['batch_sha256']==log['registration_sha256']==pin and r['run_sha256']==sha(folder/'run.json')
              and r['phase']=='reference' and r['error']=="'dict' object has no attribute 'append'"
              and 'self.frames.append(centre)' in r['traceback'] and r['moves']==[]
              and log['restored'] and not log['spent'] and not log['closures']
              and not r['tissue']['cut_events'] and len(r['monitor'])==129,'unexpected failed run')
        results[name] = dict(outcome=r['outcome'],phase=r['phase'],error=r['error'],steps=len(r['monitor']),
                             poses=0,closures=0,result=sha(folder/'result.json'),run=r['run_sha256'])
    return dict(registration=pin,outcomes=sha(root/'outcomes.json'),results=results)


def registration():
    cfg = read(SPEC)
    batch = original.registration()
    failed = interruption(cfg['interrupted'])
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149940
          and batch==read(original.OUT/'registration.json') and cfg['n']==4
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base')),
          'different advance protocol')
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    seeds,spans,_,_ = registry.inventory()
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    files = [SPEC,Path(__file__),ROOT/'scripts/task/run_bilateral_tension_v1.py']
    batch['acquisition_sources'].update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    batch.update(stage=ID,binding=cfg,interruption=failed,
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


def expose(trial,model,rng,advanced=False):
    # Never give the camera recorder the inherited tracking list or replace it while stepping.
    check(type(trial.frames) is list and type(trial.open_images) is dict,'missing dedicated buffers')
    view = SimpleNamespace(w=trial.w,port=trial.port,data=trial.data,batch=trial.batch,r=trial.r,
        raw=trial.raw,limits=trial.limits,interlock=trial.open_interlock,open_reader=trial.open_reader,
        frames=trial.open_images)
    EXPOSE(view,model,rng,advanced)


class Trial(original.Trial):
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
        self.batch,self.data,self.optical,self.open_images = batch,data,[],{}
        data['guard_records'] = {}
        folder = w.args.out/'sweep'
        folder.mkdir()
        self.limits = limits
        self.open_interlock = interlock = Interlock()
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
            for tag,pixels in self.open_images.items():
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
    with patch.multiple(original,Trial=Trial,expose=expose,OUT=OUT,LUA=LUA):
        return original.worker(port,jobs)


def seal():
    with patch.multiple(original,OUT=OUT,LUA=LUA):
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
