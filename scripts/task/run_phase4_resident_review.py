"""One P1 first cut per mount with same-pose render targets on the original moving head."""
from hashlib import sha256
from pathlib import Path
import math
import shutil
import sys
from unittest.mock import patch

import numpy as np

import run_phase4_guard_cost as prior
from run_phase4_guard_cost import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,bind,
    sensor,lens,first,sync,KINDS,at,gate,inspect,session,original,bite,arrival,optical,single_session,
    review,MODE,CLOCKS,grade,camera,entry,receipt,post_receipt,clocks,predict,ranges)
import run_phase4_render_residency as experiment
from run_phase4_render_residency import VIEWS,IDENTITY

ID = 'phase4_resident_review_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '5a2baec34c088b998d6830859c9f42d70131330652128c639f658dafb9ee473c'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'
SOURCE = Path(__file__).with_name('phase4_resident_review.lua')
BASE = HOME/prior.ID
PROBE = HOME/experiment.ID
JOINT = prior.prior
DUAL = JOINT.prior.prior
AFTER = JOINT.station.AFTER
VISIT = JOINT.VISIT
COST = prior.statistics


def script():
    raw = prior.script()
    boundary = b'local function readRole('
    check(raw.count(boundary)==1 and sha256(raw).hexdigest()==read(BASE/'registration.json')['shutter'],
          'changed original capture logic')
    return raw.split(boundary)[0]+SOURCE.read_bytes()


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4
          and cfg['seed_base']==4241004 and cfg['views']==VIEWS,'unregistered optics')
    explicit = ranges.check_registration(SPEC)
    batch = prior.registration()
    audit = read(BASE/'audit/summary.json')
    result = read(PROBE/'summary.json')
    check(cfg['control']==sha(BASE/'audit/summary.json') and cfg['camera_probe']==sha(PROBE/'summary.json')
          and result['passed'] and result['exact']==dict(warm=64,resident=64)
          and result['lock']==sha(PROBE/'lock.json') and result['scores']==sha(PROBE/'scores.json')
          and audit['verified_bites']==audit['second_verified']==4 and not audit['passed']
          and read(BASE/'registration.json')==batch and explicit==batch['explicit_ranges']
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base')),
          'unverified optical reference')
    sources = batch['acquisition_sources']
    files = [Path(__file__),SPEC,SOURCE,Path(prior.__file__),Path(experiment.__file__),experiment.LUA]
    for folder,names in ((BASE,('registration','outcomes','lock','audit/start','audit/lock','audit/scores','audit/summary')),
                         (PROBE,('registration','outcomes','lock','scores','summary'))):
        for key in names:
            path = folder/(key+'.json')
            check(sha(path)==sha(DATA/path.relative_to(HOME)),'changed record')
            files.append(path)
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different source')
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 shutter=sha256(script()).hexdigest())
    return batch


def install(s,cam,script_handle):
    check(s.getSimulationState()==s.simulation_stopped,'installation during simulation')
    handles = {}
    for role,(width,height,deg) in VIEWS.items():
        h, = s.copyPasteObjects([cam],0)
        check(h!=cam and h not in handles.values() and s.getObjectType(h)==s.object_visionsensor_type,
              'missing rendering surface')
        s.setObjectAlias(h,'Phase4Resident_'+role)
        s.setObjectParent(h,cam,False)
        s.setObjectMatrix(h,cam,IDENTITY)
        s.setExplicitHandling(h,1)
        s.setObjectInt32Param(h,s.objintparam_visibility_layer,0)
        s.setIntArray2Property(h,'resolution',[width,height])
        s.setObjectFloatParam(h,s.visionfloatparam_perspective_angle,math.radians(deg))
        s.setBoolProperty(h,'omitPacket1',True)
        check(s.getObjectParent(h)==cam and np.allclose(s.getObjectMatrix(h,cam),IDENTITY,atol=1e-12,rtol=0.)
              and s.getExplicitHandling(h)==1 and s.getObjectInt32Param(h,s.objintparam_visibility_layer)==0
              and s.getObjectChild(h,0)==-1,'unbound sensor')
        handles[role] = h
    check(s.callScriptFunction('bindReviewTargets',script_handle,cam,handles['wide'],handles['narrow']) is True,
          'review targets not installed')
    return handles


class World(prior.World):
    def start(self):
        self.receiver.targets = install(self.sim,self.cam,self.receiver.script)
        self.receiver.proofs = []
        super().start()


def validate(proof,cam,h,expected=None):
    check(set(proof)=={'surface','head','pose','matrix','near','far'} and proof['head']==cam
          and proof['surface']==h and h!=cam and type(h) is int and type(cam) is int
          and min(h,cam)>=0 and abs(proof['near']-.002)<1.e-7 and abs(proof['far']-.30)<1.e-7,
          'wrong camera or clipping range')
    matrix = np.asarray(proof['matrix'])
    check(matrix.shape==(12,) and np.isfinite(matrix).all() and np.shape(proof['pose'])==(12,)
          and np.allclose(proof['pose'],matrix,atol=1.e-12,rtol=0.)
          and (expected is None or np.allclose(matrix,expected,atol=1.e-12,rtol=0.)),'different camera ray')


class Reader(prior.Reader):
    def auxiliary(self,cam,stamp,tag,index,kind):
        check(not self.failed,'earlier shutter failure')
        self.failed = True
        seq = self.count+1
        ref = seq<=2
        check(1<=seq<=4 and self.sequence==(3 if ref else 12) and self.stamp==stamp and cam==self.sensor
              and len(self.proofs)==self.count
              and (tag,index,kind)==('arrival' if ref else 'park',1,KINDS[self.count%2]),
              'unpaired review or unexpected exposure')
        w,h,_ = camera.VIEWS[kind]
        if ref:
            check(kind not in self.buffers,'duplicate buffer')
            with patch.object(first.local,'SIZES',DUAL.build.SIZES):
                self.buffers[kind] = first.local.Buffer(w,h)
        page = self.buffers[kind]
        key,nonce = page.request()
        reply,proof = self.sim.callScriptFunction('residentCapture',self.script,cam,stamp,key,nonce,seq)
        (receipt if ref else post_receipt)(reply,cam,stamp,seq)
        validate(proof,cam,self.targets[kind])
        raw = page.receive()
        check(len(raw[0])==3*w*h and len(raw[1])==4*w*h and self.sim.getSimulationTime()==stamp,
              'stale or incomplete exposure')
        self.proofs.append(dict(proof=proof,serial=seq,kind=kind,stamp=stamp))
        self.count,self.failed = seq,False
        return raw,reply


def visit(trial,records=None):
    reader = trial.w.receiver
    key = 'pair' if records is not None else 'second'
    begin = len(reader.proofs)
    try:
        return VISIT(trial,records)
    finally:
        if key in trial.data:
            trial.data[key]['render_targets'] = reader.targets
            trial.data[key]['render_proofs'] = reader.proofs[begin:]


def worker(port,jobs):
    with (patch.multiple(prior,OUT=OUT,LUA=LUA),patch.object(DUAL,'script',script),
          patch.multiple(AFTER,World=World,Reader=Reader),patch.object(JOINT,'VISIT',visit)):
        return prior.worker(port,jobs)


def seal():
    with patch.multiple(prior,OUT=OUT,LUA=LUA),patch.object(DUAL,'script',script):
        return prior.seal()


def stations(record,role):
    targets = record['render_targets']
    proofs = record['render_proofs']
    head,stamp = record['sensor'],record['stamp']
    check(role in ('pair','second') and set(targets)==set(KINDS) and len(set([head,*targets.values()]))==3
          and len(proofs)==2,'missing or aliased render target')
    matrix = np.column_stack((record['cam_R'],record['cam_t'])).ravel()
    for i,kind in enumerate(KINDS):
        item = proofs[i]
        seq = (1 if role=='pair' else 3)+i
        check(item['kind']==kind and item['serial']==seq and item['stamp']==stamp,'unexpected surface order')
        validate(item['proof'],head,targets[kind],matrix)
        receipt_fn = receipt if role=='pair' else post_receipt
        receipt_fn(record['frames'][kind]['shutter'],head,stamp,seq)
    return dict(ids=targets,head=head,proofs=proofs)


def timing(record,role):
    proof = stations(record,role)
    return dict(prior.timing(record,role),targets=proof)


def statistics(scores,baseline):
    with patch.object(prior,'BASE',BASE):
        stats = COST(scores,baseline)
    for case in scores.values():
        views = [case[key]['timing']['targets'] for _,key in grade.ROLES if case[key]]
        check(len({(v['head'],*(v['ids'][k] for k in KINDS)) for v in views})<=1,'sensor replaced between visits')
    return dict(stats,render_targets=sum(2 for case in scores.values() for _,key in grade.ROLES if case[key]))


def installation(args,batch):
    scene = experiment.scene
    dest = DATA/(ID+'_install')
    check(args.port==24780 and args.host=='127.0.0.1','unexpected interface address')
    dest.mkdir(exist_ok=False)
    emit(dest/'registration.json',batch)
    path = dest/'combined.lua'
    with path.open('xb') as file:
        file.write(script())
    check(sha(path)==batch['shutter'],'different shutter')
    args.stage_dir = dest
    with scene.optics.lane.dedicated(args.launch_simulator,args.port,dest/'simulator.log') as proc:
        client,sim = scene.simtools.connect(args)
        copy = scene.simtools.load_scene(client,sim,args,scene.SCENE,'stopped.ttt')
        check(sha(copy)==sha(scene.SCENE),'changed staged scene')
        cam = scene.simtools.aliases(sim)[read(experiment.CAMERA)['camera']['alias']]
        with patch.object(first.shutter,'LUA',path),first.shutter.channel(
                sim,DUAL.build.BUILD/first.local.DLL,batch['module']) as channel:
            handles = install(sim,cam,channel.script)
            check(sim.getSimulationState()==sim.simulation_stopped,'unexpected movement')
    check(proc['exited'] and proc['ports_free'],'installation incomplete')
    emit(dest/'check.json',dict(start=sha(dest/'registration.json'),script=sha(path),cam=cam,
                               handles=handles,exited=True))
    print('seal',sha(dest/'check.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        predict(exp,args.predict)
    elif args.score:
        with patch.multiple(grade,timing=timing,statistics=statistics):
            grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            installation(args,batch)
        else:
            dest = DATA/(ID+'_install')
            proof = read(dest/'check.json')
            check(sha(dest/'check.json')==args.collect and proof['exited'] and proof['script']==batch['shutter']
                  and sha(dest/'registration.json')==proof['start'] and read(dest/'registration.json')==batch,
                  'installation mismatch')
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
