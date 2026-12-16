"""Closed simulation prefix with a single original-pose, post-arrival paired interlock."""
from hashlib import sha256
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_role_wall as wall
from run_phase4_role_wall import ROOT,HOME,DATA,check,read,sha,emit,registry,pilot,SLOTS,live,old,camera
import run_phase4_closed_stage_v2 as prefix
import phase4_review_origin as origin
import phase4_entry_bind as bind
import phase4_entry_bind_audit as audit
from phase4_role_capture import sensor,build,lens,first
from phase4_entry_bind import host

ID = 'phase4_entry_bind_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'ca468bdc80a6e897cfbbc5588e3066c3dc4b7702c2ab1ed0ba8e70c260260d67'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
sync = wall.previous
borrow = sync.previous
KINDS = ('wide','narrow')
MECHANICS = HOME/wall.ID
PRIOR = HOME/origin.ID


def script():
    # Retain the previously tested WORK transport and the exact native role render.
    src = build.AUX.read_bytes()
    for old_line,new_line in [
        (b'{0,2,2,2,3,4,5,6,7,8}',b'{3,3}'),
        (b'local paired = seq==3 or seq==4',b'local paired = seq==2'),
        (b'stamp>last and',b'stamp==last and'),
        (b'(seq==1 and not active and same(before,normal)) or\n           (seq>1 and active and',
         b'(active and'),
        (b'seq==4 and detail or wide',b'seq==2 and detail or wide')]:
        check(src.count(old_line)==1,'wrong auxiliary source')
        src = src.replace(old_line,new_line)
    return build.WORK.read_bytes()+b'\n'+src


def calibration():
    poses = []
    lock = read(origin.BASE/'lock.json')
    for name in SLOTS:
        path = origin.rig.OUT/name/'run.json'
        check(sha(path)==lock[name+'/run.json'],'different calibration history')
        station = read(path)['stops']['arrival']['stations'][origin.INDEX]
        check(station['pose']==list(host.fsm.REVIEW),'different REVIEW pose')
        poses.append({k:station[k] for k in ('cam_R','cam_t')})
    check(all(v==poses[0] for v in poses),'different measured calibration')
    sensor.validate_camera(poses[0])
    return poses[0]


def registration():
    batch = wall.registration()
    cfg = read(SPEC)
    base = read(MECHANICS/'audit/summary.json')
    prior = read(PRIOR/'summary.json')
    check(sha(SPEC)==PIN and cfg['seed_base']==4149890 and cfg['id']==ID and cfg['n']==4
          and cfg['slots']==SLOTS and cfg['review']==list(host.fsm.REVIEW)==[0.,4.5,.088]
          and cfg['camera']==batch['closed_stage']['camera']
          and all(cfg[k]==batch['sweep'][k] for k in ('views','build','response'))
          and batch==read(MECHANICS/'registration.json')
          and base['passed'] and base['shots']==base['replayed']==base['timely']==36
          and cfg['previous']==sha(MECHANICS/'audit/summary.json')
          and base['lock']==sha(MECHANICS/'lock.json') and base['scores']==sha(MECHANICS/'audit/scores.json')
          and cfg['origin']==sha(PRIOR/'summary.json') and not prior['passed']
          and prior['modes']['fixed']['paired']==3 and prior['scores']==sha(PRIOR/'scores.json')
          and prior['lock']==sha(PRIOR/'lock.json') and read(PRIOR/'start.json')==origin.design()
          and read(PRIOR/'lock.json')['start']==sha(PRIOR/'start.json'),'changed fixture')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    files = [MECHANICS/k for k in ('registration.json','lock.json','audit/scores.json','audit/summary.json')]
    files += [PRIOR/(k+'.json') for k in ('start','lock','scores','summary')]
    check(all(sha(f)==sha(DATA/f.relative_to(HOME)) for f in files),'changed historical report')
    files += [SPEC,Path(__file__),Path(prefix.__file__),Path(origin.__file__),Path(bind.__file__),
              Path(host.__file__),Path(host.fsm.__file__),Path(sys.modules[host.Veto.__module__].__file__),
              Path(audit.__file__),Path(audit.closed.__file__),host.CALIBRATION,host.PROOF]
    sources = batch['acquisition_sources']
    sources.update(read(PRIOR/'start.json')['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed source')
    host.parameters()
    batch.pop('sweep')
    batch.update(stage=ID,binding=cfg,review=calibration(),shutter=sha256(script()).hexdigest(),
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def receipt(reply,sensor_id,stamp,seq):
    check(type(seq) is int and seq in (1,2),'invalid pair order')
    w,h,deg = camera.VIEWS[KINDS[seq-1]]
    check(set(reply)=={'sensor','serial','stamp','work','before','during','after','seconds'}
          and all(type(reply[k]) is int for k in ('serial','sensor','work'))
          and reply['sensor']==sensor_id and reply['serial']==seq and reply['stamp']==stamp
          and reply['work']==3 and first.shutter.matches(reply['before'],lens.WORK)
          and first.shutter.matches(reply['after'],lens.WORK)
          and first.shutter.matches(reply['during'],dict(width=w,height=h,angle=math.radians(deg),omit=True))
          and set(reply['seconds'])==set(camera.CLOCKS)
          and all(type(v) in (int,float) and math.isfinite(v) and v>=0. for v in reply['seconds'].values()),
          'unbound REVIEW shutter')


class Reader(lens.Retained):
    count = 0

    def capture(self,cam,stamp,role):
        check(self.sequence<4 and self.count==(2 if self.sequence==3 else 0),'wrong WORK slot')
        raw,reply = super().capture(cam,stamp,role)
        return borrow.Fields(raw,self.buffers[role]),reply

    def auxiliary(self,cam,stamp,tag,index,kind):
        check(not self.failed,'previous shutter failed')
        self.failed = True
        check(self.sequence==3 and self.stamp==stamp and cam==self.sensor and self.count<2
              and (tag,index,kind)==('arrival',1,KINDS[self.count]),'out-of-order review')
        w,h,_ = camera.VIEWS[kind]
        with patch.object(first.local,'SIZES',build.SIZES):
            page = self.buffers[kind] = first.local.Buffer(w,h)
        key,nonce = page.request()
        seq = self.count+1
        reply = self.sim.callScriptFunction('roleCapture',self.script,cam,stamp,key,nonce,seq)
        receipt(reply,cam,stamp,seq)
        raw = page.receive()
        check(len(raw[0])==3*w*h and len(raw[1])==4*w*h and self.sim.getSimulationTime()==stamp,
              'invalid REVIEW payload')
        self.count,self.failed = seq,False
        return raw,reply


def station(pair):
    return dict(cam_R=pair[0].tolist(),cam_t=pair[1].tolist())


def at(pair,target):
    check(origin.rig.same_pose(pair,sensor.validate_camera(target)),'uncalibrated station')


def arms(w):
    result = {}
    for name in ('psm1','psm2','psm3'):
        q,state = w._tool_q(name)
        jaws = [w.sim.getJointPosition(w.by[n]) for n in w.arm_cfg[name]['grip_joints']]
        check(q.shape==(6,) and len(jaws)==2 and np.isfinite([*q,state['jaw'],*jaws]).all(),
              'missing arm state')
        result[name] = dict(q=q.tolist(),jaw=state['jaw'],joints=jaws)
    return result


def visit(trial,records):
    started = perf_counter_ns()
    w,p = trial.w,trial.port
    work = bind.credential(records)
    stamp = work['stamp']
    entry = trial.data['pair'] = dict(work=work,stamp=stamp,sensor=w.cam,pose=list(host.fsm.REVIEW),
                                     frames={},guards=[],accepted=False,committed=False)
    home = trial.batch['binding']['camera']

    def guard(pose,target):
        actual = w.camera()
        snapshot = arms(w)
        check(not entry['guards'] or entry['guards'][0]['arms']==snapshot,'arm or jaw moved')
        at(actual,target)
        check(w.sim.getSimulationTime()==stamp and not w.markers and w.far==.30
              and not p.closures and p.closed() and np.array_equal(p.q(),work['q'])
              and np.array_equal(p.grip(),work['jaws']) and w.cam==work['sensor']
              and w.receiver.sequence==3 and not w.receiver.failed and len(trial.raw)==144
              and w.audit_plain()==trial.r['plain'] and bind.credential(records)==work
              and np.allclose(w.target_of(w.view),pose,rtol=0.,atol=1.e-7),'unbound tool or station')
        sample = sync.sample(w,p.safe,True)
        check(sample['stamp']==stamp,'stale veto')
        entry['guards'].append(dict(pose=pose,actual=station(actual),sample=sample,arms=snapshot))
        return actual

    def still():
        measured = guard(entry['pose'],entry)
        live.check_camera(measured,entry)
        check(entry['guards'][-1]['sample']['digest']==entry['guards'][1]['sample']['digest'],
              'changed safety readings between lenses')

    def expose(kind):
        arrays,meta = borrow.expose(w,'arrival',1,kind,stamp,trial.data['seed'])
        entry['frames'][kind] = meta
        trial.optical.append((meta,arrays))
        return arrays,meta

    guard(home,trial.batch['station'])
    try:
        check(w.command(w.view,*entry['pose'],n=0),'review command refused')
        entry.update(station(guard(entry['pose'],trial.batch['review'])))
        bind.read_pair(*trial.channels,entry,expose,still)
    finally:
        check(w.command(w.view,*home,n=0),'controller home refused')
        entry['returned'] = station(guard(home,trial.batch['station']))
        entry['elapsed_ms'] = (perf_counter_ns()-started)*1.e-6
    check(entry['accepted'] and entry['committed'],'paired reference refused')


def measured(trial,stream,reader,rng,settings,tag,records,images):
    w,p = trial.w,trial.port
    at(w.camera(),trial.batch['station'])
    original = p.safe
    event = trial.data['guard_records'][tag] = dict(work=[],visits=[],ordinary=sync.sample(w,original,False))
    with patch.object(p,'safe',lambda:sync.gate(w,original,event['work'],event['ordinary'])):
        command = live.measure(trial,stream,reader,rng,settings,tag,records,images)
    if tag=='arrival':
        check(command is None and records[tag]['consumed'],'unconfirmed WORK')
        try:
            try:
                visit(trial,records)
            except bind.fsm.Stop as exc:
                raise ValueError('unverified first reference') from exc
        except Exception:
            # Preserve only a scoring sidecar for the completed WORK. No more tool commands.
            with w.truth.purpose('scoring'):
                trial.data['scoring_sidecars'][tag] = dict(stamp=w.sim.getSimulationTime(),
                    tcp=first.cut.grip.matrix(w,w.cutter+'_tcp').tolist())
            raise
    return command


class Trial(prefix.Trial):
    def handoff(self,data):
        self.batch = read(self.w.args.out.parent/'registration.json')
        self.data,self.optical = data,[]
        self.data['guard_records'] = {}
        folder = self.w.args.out/'sweep'
        folder.mkdir()
        bind.reset(*self.channels[:2])
        reader = self.w.receiver
        try:
            with patch.dict(first.host.packet.VIEWS,camera.VIEWS):
                super().handoff(data)
                check(reader.sequence==4 and reader.count==2 and not reader.failed,'short binding')
        finally:
            data['restored'] = reader.sim.callScriptFunction('releaseWorkLens',reader.script)
            check(data['restored'] is True,'lens not released')
            for meta,arrays in self.optical:
                start = perf_counter_ns()
                file = folder/meta['file']
                with file.open('xb') as f:
                    np.savez(f,rgb=arrays[0],depth=arrays[1],valid=arrays[2])
                meta.update(sha256=sha(file),store_ms=(perf_counter_ns()-start)*1.e-6)


def worker(port,jobs):
    with LUA.open('xb') as out:
        out.write(script())
    check(sha(LUA)==read(OUT/'registration.json')['shutter'],'unverified shutter')
    models,selection = host.parameters()
    with (sensor.ADAPTER.run.__globals__['channel']() as pipe,
          host.projected.channel(models,selection) as narrow,
          patch.object(Trial,'channels',(pipe,narrow,models,selection),create=True),
          patch.object(first.pairs.screen,'UncutWorld',sync.World),
          patch.object(first.local,'Buffer',borrow.direct.Borrowed),
          patch.object(first.host,'convert',borrow.work),
          patch.multiple(first.build,BUILD=build.BUILD,LUA=LUA),
          patch.object(first.shutter,'Shutter',Reader),
          patch.object(prefix,'measured_frame',measured),
          patch.multiple(first,Trial=Trial,eye=wall)):
        return first.worker(port,jobs)


def seal():
    with patch.object(live,'OUT',OUT):
        files = live.seal()
    check(LUA.read_bytes()==script(),'different shutter')
    return dict(files,**{'combined.lua':sha(LUA)})


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    if args.predict or args.score:
        audit.run(sys.modules[__name__],args.predict or args.score,bool(args.score))
        raise SystemExit(0)
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        print('verified',ID,len(batch['acquisition_sources']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
