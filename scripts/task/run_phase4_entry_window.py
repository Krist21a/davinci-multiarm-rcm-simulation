"""Single live post-WORK reference with a constant-pitch narrow window before the near approach."""
from hashlib import sha256
from pathlib import Path
import shutil
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import run_phase4_entry_bind as previous
from run_phase4_entry_bind import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,host,bind,wall,
                                   live,old,sensor,lens,first,borrow,sync,KINDS,at,audit)
import phase4_first_stage_audit_v2 as stage
import phase4_narrow_window_replay as proof
import phase4_wide_response_replay as wide
import verify_phase4_narrow_window_camera as build
from verify_phase4_narrow_window_camera import roi

ID = build.ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'cadbd1ae392d8ed87dc214edb87e3bc82be350123e71883507490d048c37af94'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
PRIOR = HOME/previous.ID
WINDOW = HOME/proof.ID
WIDE = HOME/wide.ID
camera = SimpleNamespace(VIEWS=dict(previous.camera.VIEWS,narrow=roi.VIEW))


def registration():
    cfg = read(SPEC)
    batch = previous.registration()
    baseline = read(PRIOR/'audit/summary.json')
    reduction = read(WINDOW/'summary.json')
    color = read(WIDE/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149900 and cfg['slots']==SLOTS
          and all(cfg[k]==batch['binding'][k] for k in ('camera','review','response','n'))
          and cfg['views']=={k:list(v) for k,v in camera.VIEWS.items()}
          and batch==read(PRIOR/'registration.json') and baseline['physical']==sha(PRIOR/'lock.json')
          and cfg['previous']==sha(PRIOR/'audit/summary.json') and baseline['accepted']==2
          and baseline['pairs']==baseline['replayed']==4 and not baseline['passed']
          and baseline['scores']==sha(PRIOR/'audit/scores.json') and baseline['lock']==sha(PRIOR/'audit/lock.json')
          and cfg['window']==sha(WINDOW/'summary.json') and reduction['passed'] and reduction['equal']==164
          and cfg['wide_test']==sha(WIDE/'summary.json') and not color['passed']
          and read(WINDOW/'start.json')['view']==list(roi.VIEW) and stage.control is old.control,
          'unverified optics or approach')
    binary = build.verify(cfg['build'])
    files = [PRIOR/k for k in ('registration.json','lock.json','audit/summary.json','audit/scores.json',
                                'audit/lock.json','audit/start.json')]
    files += [WINDOW/'build'/(k+'.json') for k in ('start','summary')]
    check(all(sha(f)==sha(previous.OUT/f.relative_to(PRIOR)) for f in files[:6])
          and all(sha(f)==sha(build.BUILD/f.name) for f in files[6:]),'changed evidence')
    sources = batch['acquisition_sources']
    for folder,raw in ((WINDOW,proof.OUT),(WIDE,wide.OUT)):
        plan,results = read(folder/'start.json'),read(folder/'summary.json')
        locked = read(folder/'lock.json')
        paths = [folder/(k+'.json') for k in ('start','lock','scores','summary')]
        check(locked['start']==sha(paths[0]) and results['lock']==sha(paths[1])
              and results['scores']==sha(paths[2]) and locked['predictions']==sha(raw/'predictions.json')
              and all(sha(p)==sha(raw/p.name) for p in paths),'changed optical measurements')
        files += paths
        sources.update(plan['sources'])
    sources.update(read(WINDOW/'build/start.json')['sources'])
    files += [SPEC,Path(__file__),Path(stage.__file__),Path(stage.original.__file__)]
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different source')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping camera noise')
    batch.update(stage=ID,binding=cfg,shutter=sha256(build.script()).hexdigest(),module=binary,
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def receipt(reply,cam,stamp,seq):
    with patch.dict(previous.camera.VIEWS,camera.VIEWS):
        previous.receipt(reply,cam,stamp,seq)


class Reader(previous.Reader):
    def capture(self,cam,stamp,role):
        check(self.sequence<lens.SHOTS and self.count==(2 if self.sequence>=3 else 0),
              'work before the bound reference')
        raw,reply = lens.Retained.capture(self,cam,stamp,role)
        return borrow.Fields(raw,self.buffers[role]),reply


class Trial(old.parent.Trial):
    def handoff(self,data):
        self.batch = read(self.w.args.out.parent/'registration.json')
        self.data,self.optical = data,[]
        data['guard_records'] = {}
        folder = self.w.args.out/'sweep'
        folder.mkdir()
        reader = self.w.receiver
        bind.reset(*self.channels[:2])
        try:
            with patch.dict(first.host.packet.VIEWS,camera.VIEWS):
                super().handoff(data)
                check(data['pair']['accepted'] and reader.sequence==9 and reader.count==2
                      and not reader.failed,'short or unconfirmed closed approach')
        finally:
            data['restored'] = reader.sim.callScriptFunction('releaseWorkLens',reader.script)
            check(data['restored'] is True,'lens not released')
            for meta,arrays in self.optical:
                start = perf_counter_ns()
                file = folder/meta['file']
                with file.open('xb') as f:
                    np.savez(f,rgb=arrays[0],depth=arrays[1],valid=arrays[2])
                meta.update(sha256=sha(file),store_ms=(perf_counter_ns()-start)*1.e-6)


def measured(trial,stream,reader,rng,settings,tag,records,images):
    if tag in old.control.ORDER[3:]:
        entry = trial.data['pair']
        check(entry['accepted'] is True and entry['committed'] is True and trial.w.receiver.count==2
              and entry['work']==bind.credential({k:records[k] for k in old.control.ORDER[:3]}),
              'approach without reference')
        live.check_camera(trial.w.camera(),entry['returned'])
    return previous.measured(trial,stream,reader,rng,settings,tag,records,images)


def worker(port,jobs):
    with LUA.open('xb') as file:
        file.write(build.script())
    check(sha(LUA)==read(OUT/'registration.json')['shutter'],'unverified shutter')
    models,selection = host.parameters()
    with (sensor.ADAPTER.run.__globals__['channel']() as pipe,roi.channel(models,selection) as narrow,
          patch.object(Trial,'channels',(pipe,narrow,models,selection),create=True),
          patch.object(first.pairs.screen,'UncutWorld',sync.World),
          patch.object(first.local,'Buffer',borrow.direct.Borrowed),patch.object(first.host,'convert',borrow.work),
          patch.multiple(first.build,BUILD=build.BUILD,LUA=LUA),
          patch.object(first.shutter,'Shutter',Reader),patch.object(previous.build,'SIZES',build.SIZES),
          patch.dict(previous.camera.VIEWS,camera.VIEWS),
          patch.object(old.parent,'measured_frame',measured),patch.object(old.parent.near,'Sequence',old.control.Sequence),
          patch.multiple(first,Trial=Trial,eye=wall)):
        return first.worker(port,jobs)


def seal():
    with patch.object(live,'OUT',OUT):
        files = live.seal()
    check(LUA.read_bytes()==build.script(),'changed shutter')
    return dict(files,**{'combined.lua':sha(LUA)})


def grade_slot(exp,name,batch,pred,models,selection,reader,runtime):
    folder = OUT/name
    log,result = read(folder/'run.json'),read(folder/'result.json')
    obs = log['observations']
    stage.receipts(log)
    check(list(log['guard_records'])==list(obs) and obs and result['controller_sha256']==
          result['physics_sha256']==batch['controllers']['monitored'],'missing mechanical evidence')
    for tag,row in obs.items():
        event = log['guard_records'][tag]
        check(event['visits']==[] and len(event['work'])==1,'unverified WORK guard')
        control,actual = event['ordinary'],event['work'][0]
        sync.review.validate(control,False,row['stamp'])
        sync.review.validate(actual,True,row['stamp'])
        check(control['digest']==actual['digest'] and (not row['consumed']
              or actual['ns']<=row['parts_ns'][0]),'mismatched same-time safety inputs')
    entry = log.get('pair')
    check(bool(entry)==bool(pred)==bool(obs.get('arrival',{}).get('consumed')),'missing first shot')
    grade = stage.original.audit(folder,batch,reader,runtime)
    grade['binding'] = audit.pair_grade(exp,entry,log,batch,pred,models,selection) if entry else None
    check(result['truth']['contact_monitor']['snapshot']==len(obs)+(len(entry['guards']) if entry else 0),
          'missing safety transaction')
    if not entry or not entry['accepted']:
        check(result['outcome']=='rejected' and len(result['moves'])<=1 and len(obs)<=3
              and not grade['approached'] and grade['support']['steps']<=144,'advanced after refusal')
    return grade


def summarize(grades,before):
    check(list(grades)==list(before)==SLOTS,'changed coverage')
    motion = stage.original.summarize(grades)
    rows = [g['binding'] for g in grades.values() if g['binding']]
    older = [g['binding']['acquisition_ms'][1] for g in before.values()]
    times = [r['acquisition_ms'][1] for r in rows]
    faster = len(times)==4 and all(0.<t<=200. for t in times) and median(times)<median(older)
    paired = len(rows)==4 and all(r['accepted'] and r['matched'] and r['negatives']==6 for r in rows)
    timely = sum(r['elapsed_ms']<=200. for r in rows)
    good = bool(paired and faster and motion['passed'] and motion['support_steps']==828
                and not motion['closures'] and motion['static_passed']==8)
    return dict(motion=motion,pairs=len(rows),accepted=sum(r['accepted'] for r in rows),
                replayed=sum(r['matched'] for r in rows),negatives=sum(r['negatives'] for r in rows),
                narrow_ms=times,prior_ms=older,narrow_improved=faster,binding_passed=paired,
                closed_passed=good,excursion_timely=timely,passed=good and timely==4,
                new_families=0,cut_authority=False,qualification=False)


def score(exp,pin):
    batch = audit.verify(exp,pin)
    predictions = read(REPORT/'predictions.json')
    models,selection = host.parameters()
    runtime = stage.native.LuaRuntime()
    original = stage.original.mechanics
    def mechanics(folder,log,result,registered):
        at(sensor.validate_camera(log['station_audit']),registered['station'])
        return original(folder,log,result,dict(registered,station=log['station_audit']))
    with (patch.dict(stage.shutter.VIEWS,work=stage.window.VIEW),
          patch.dict(host.packet.VIEWS,work=stage.window.VIEW),
          patch.multiple(stage.original,mechanics=mechanics,Sequence=old.control.Sequence),
          wall.channel(stage.archive.constants()) as reader):
        grades = {name:grade_slot(exp,name,batch,predictions[name],models,selection,reader,runtime)
                  for name in SLOTS}
    report = summarize(grades,read(PRIOR/'audit/scores.json'))
    audit.verify(exp,pin)
    emit(REPORT/'scores.json',grades)
    emit(REPORT/'summary.json',dict(report,lock=pin,scores=sha(REPORT/'scores.json'),physical=sha(OUT/'lock.json')))
    print(report,flush=True)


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
        batch = audit.closed.verify(exp,args.predict)
        with patch.object(host.projected,'channel',roi.channel):
            audit.predict(exp,read(OUT/'lock.json'),batch)
        audit.closed.verify(exp,args.predict)
    elif args.score:
        score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,
              'fresh F directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
