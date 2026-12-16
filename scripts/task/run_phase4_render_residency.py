"""Same-ray camera timing in a disposable closed P1 scene. No image is used for control."""
from hashlib import sha256
import math
from pathlib import Path
import shutil
from statistics import mean
from time import monotonic,sleep,perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_ecm_groups_v2 as reference
from run_phase4_ecm_groups_v2 import (HOME,DATA,ROOT,pilot,read,sha,emit,check,SLOTS,ROLES,pairs,
                                      physical,prior,scene,TARGET,HOME_VIEW)

ID = 'phase4_render_residency_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = Path(__file__).with_name('phase4_render_residency.lua')
PARENT = HOME/'phase4_guard_cost_v1'
PROOF = '9a5d906f59161b1aa84a35d65bb81c88f3d4ce8418af1b4651e6af55baf7654e'
CAMERA = ROOT/'config/endoscope/endoscope.json'
REFERENCE = HOME/reference.ID
REF_PIN = '105f391b3d6aedc2f9951a32db0a8dd5ba74c115f1f486298e2f3e38e58487b1'
VIEWS = read(PARENT/'registration.json')['binding']['views']
MODES = ('switch','resident','warm')
IDENTITY = np.eye(3,4).ravel().tolist()


def registration():
    check(sha(PARENT/'audit/summary.json')==PROOF and sha(REFERENCE/'summary.json')==REF_PIN
          and read(REFERENCE/'summary.json')['physical'] and read(PARENT/'audit/summary.json')['review_passed']
          and sha(PARENT/'audit/scores.json')==read(PARENT/'audit/summary.json')['scores']
          and sha(PARENT/'registration.json')==read(PARENT/'lock.json')['registration.json']
          and sha(PARENT/'lock.json')==read(PARENT/'audit/summary.json')['physical']
          and list(VIEWS)==['wide','narrow'] and [v[:2] for v in VIEWS.values()]==[[512,512],[1728,1280]],
          'unverified reference')
    batch = scene.attempt.registration()
    files = [Path(__file__),Path(reference.__file__),Path(scene.__file__),CAMERA,LUA,scene.SCENE,
             PARENT/'registration.json',PARENT/'lock.json',PARENT/'audit/summary.json',PARENT/'audit/scores.json',
             REFERENCE/'summary.json']
    batch['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    batch.update(stage=ID,comparison=dict(views=VIEWS,modes=list(MODES),authority=False,qualification=False,
        design='Reproduce the four established closed P1 trajectories, 207 steps each. Eight WORK to '
               'REVIEW and back visits per slot. Original ECM controller, no collision substitutions. '
               'No random draws or perception inputs. The inherited seed is an unused slot label. '
               'Compare native WORK resize and restore, a resident fixed-size optical copy parented '
               'at identity and a same-sensor warm read after a separately declared priming render. '
               'Rotate the six orders over 32 stops. Use wide and narrow per stop. Retain every cold '
               'start. Prime only the warm diagnostic. Never credit that second read to a live budget. '
               'Require exact RGB and metric depth bytes for all 64 triplets and identical sensor '
               'matrices to 1e-12. Require unchanged motion, jaws, nodes, contacts and camera return. '
               'Require lower mean resident render-plus-read and lens time than switching in each '
               'view for both orders relative to the switch. Keep simulator and host clocks separate. '
               'No second closure, independent family, authority, qualification or budget change.'))
    return batch


def attach(s,cam):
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
    script = s.createScript(s.scripttype_customization,LUA.read_text(encoding='ascii'),0,'lua')
    deadline = monotonic()+10.
    while True:
        try:
            ready = s.callScriptFunction('renderReady',script)
            break
        except Exception:
            if monotonic()>deadline:
                raise
            sleep(.1)
    check(ready is True and s.getSimulationState()==s.simulation_stopped,'camera not ready')
    return handles,script


class World(pairs.screen.UncutWorld):
    def start(self):
        self.surfaces,self.profiler = attach(self.sim,self.cam)
        super().start()


def ordering(slot,tag):
    from itertools import permutations
    index = SLOTS.index(slot)*len(ROLES)+ROLES.index(tag)
    return tuple(permutations(MODES))[index%6]


def capture(sim,script,cam,handles,stamp,seq,role,mode):
    h = handles[role] if mode=='resident' else cam
    width,height,deg = VIEWS[role]
    start = perf_counter_ns()
    row = sim.callScriptFunction('renderSample',script,cam,h,stamp,seq,mode,width,height,math.radians(deg))
    duration = perf_counter_ns()-start
    check('error' not in row,'camera failure: '+str(row.get('error')))
    rgb,depth = bytes(row.pop('rgb')),bytes(row.pop('z'))
    check(len(rgb)==width*height*3 and len(depth)==width*height*4 and row['seq']==seq
          and row['stamp']==stamp==sim.getSimulationTime() and row['h']==h and row['mode']==mode,
          'wrong exposure')
    row.update(role=role,host_ns=duration,rgb_hash=sha256(rgb).hexdigest(),depth_hash=sha256(depth).hexdigest())
    return row,np.frombuffer(rgb,'u1'),np.frombuffer(depth,'u1')


def preflight(args):
    folder = DATA/(ID+'_stopped')
    check(args.stage_dir.resolve()==folder and args.out.resolve()==folder and args.port==24780
          and args.host=='127.0.0.1','wrong preflight')
    batch = registration()
    folder.mkdir(exist_ok=False)
    emit(folder/'start.json',batch)
    with scene.optics.lane.dedicated(args.launch_simulator,args.port,folder/'simulator.log') as proc:
        client,sim = scene.simtools.connect(args)
        copy = scene.simtools.load_scene(client,sim,args,scene.SCENE,'stopped.ttt')
        check(sha(copy)==sha(scene.SCENE),'changed staged scene')
        cam = scene.simtools.aliases(sim)[read(CAMERA)['camera']['alias']]
        handles,script = attach(sim,cam)
        rows = []
        for role in VIEWS:
            for mode in MODES:
                row,rgb,z = capture(sim,script,cam,handles,sim.getSimulationTime(),len(rows)+1,role,mode)
                rows.append(row)
        check(sim.getSimulationState()==sim.simulation_stopped,'started simulation')
    check(proc['exited'] and proc['ports_free'],'process still open')
    emit(folder/'check.json',dict(rows=rows,start=sha(folder/'start.json'),exited=True))
    print('stopped camera interface verified',len(rows),flush=True)
    print('seal',sha(folder/'check.json'),flush=True)


def sweep(trial,tag,seed,cfg,row):
    w,p = trial.w,trial.port
    stamp,q,jaws = w.sim.getSimulationTime(),p.q().copy(),p.grip().copy()
    initial = w.camera()
    sensor = w.cam
    check(len(trial.raw)==cfg['steps'][ROLES.index(tag)] and cfg['poses'][:2]==[HOME_VIEW,TARGET],
          'unexpected hold')
    def guard(pose):
        check(w.sim.getSimulationTime()==stamp and np.array_equal(p.q(),q) and np.array_equal(p.grip(),jaws)
              and p.safe() and p.closed() and not p.closures and w.cam==sensor and w.far==.30
              and not w.markers and w.audit_plain()==trial.r['plain']
              and np.allclose(w.target_of(w.view),pose,atol=1.e-6,rtol=0.),'changed hold')
    guard(HOME_VIEW)
    row.update(stamp=stamp,steps=len(trial.raw),sensor=sensor,q=q.tolist(),jaws=jaws.tolist(),stations=[])
    for pose in (TARGET,HOME_VIEW):
        check(w.command(w.view,*pose,n=0),'camera refused')
        guard(pose)
        R,t = w.camera()
        view = dict(pose=pose,cam_R=R.tolist(),cam_t=t.tolist(),accepted=True)
        row['stations'].append(view)
        if pose==TARGET:
            slot = w.args.challenge
            row.update(handles=w.surfaces,frames=[])
            for role in VIEWS:
                for mode in ordering(slot,tag):
                    seq = 6*ROLES.index(tag)+len(row['frames'])+1
                    record,rgb,z = capture(w.sim,w.profiler,sensor,w.surfaces,stamp,seq,role,mode)
                    path = w.args.out/'sweep'/f'{seq:02}_{role}_{mode}.npz'
                    with path.open('xb') as f:
                        np.savez(f,rgb=rgb,z=z)
                    row['frames'].append(dict(record,file=path.name,sha256=sha(path)))
                    guard(pose)
                    check(prior.same_pose((R,t),w.camera()),'shifted lens')
    back = w.camera()
    check(prior.same_pose(initial,back),'changed WORK pose')
    row.update(return_R=back[0].tolist(),return_t=back[1].tolist())


def worker(port,jobs):
    with patch.object(pairs.screen,'UncutWorld',World),patch.object(prior,'sweep',sweep):
        return prior.worker(port,jobs)


def seal():
    with patch.object(prior,'OUT',OUT):
        return prior.seal()


def poses(stops,cfg,home,calibration):
    check(list(stops)==list(ROLES) and cfg['poses'][:2]==[HOME_VIEW,TARGET],'changed sequence')
    largest = returned = 0.
    for row in stops.values():
        back = np.asarray(row['return_R']),np.asarray(row['return_t'])
        returned = max(returned,physical.distance(home,back))
        for view,expected in zip(row['stations'],(TARGET,HOME_VIEW),strict=True):
            check(view['pose']==expected and view['accepted'],'invalid camera')
            pose = physical.validate_camera(view)
            ref = home if expected==HOME_VIEW else calibration.setdefault('review',pose)
            largest = max(largest,physical.distance(ref,pose))
    distinct = physical.distance(home,calibration['review'])>1.e-8
    return dict(max_matrix_delta=largest,max_return_delta=returned,distinct=distinct,
                stable=distinct and max(largest,returned)<=1.e-8)


def frame(row,folder):
    name = f"{row['seq']:02}_{row['role']}_{row['mode']}.npz"
    path = folder/'sweep'/name
    check(row['file']==name and sha(path)==row['sha256'],'changed raw frame')
    width,height,_ = VIEWS[row['role']]
    with np.load(path,allow_pickle=False) as raw:
        check(set(raw.files)=={'rgb','z'},'unexpected payload')
        rgb,z = raw['rgb'],raw['z']
    check(rgb.dtype==z.dtype==np.uint8 and rgb.shape==(3*width*height,) and z.shape==(4*width*height,)
          and sha256(rgb).hexdigest()==row['rgb_hash'] and sha256(z).hexdigest()==row['depth_hash']
          and np.isfinite(z.view('<f4')).all() and np.ptp(z.view('<f4'))>0 and np.ptp(rgb)>0,'bad image')
    return rgb,z


def samples(slot,stops):
    records = []
    for tag,stop in stops.items():
        R,t = physical.validate_camera(stop['stations'][0])
        matrix = np.column_stack((R,t)).ravel()
        order = ordering(slot,tag)
        ids = stop['handles']
        check(set(ids)==set(VIEWS) and len(set([*ids.values(),stop['sensor']]))==3,'incorrect bindings')
        check(len(stop['frames'])==6,'missing exposure')
        for j,(role,(width,height,deg)) in enumerate(VIEWS.items()):
            triplet = {}
            pixels = {}
            for i,mode in enumerate(order):
                row = stop['frames'][3*j+i]
                seq = 6*ROLES.index(tag)+3*j+i+1
                h = ids[role] if mode=='resident' else stop['sensor']
                check(row['stamp']==stop['stamp'] and row['seq']==seq and row['role']==role
                      and row['mode']==mode and row['h']==h and row['during'][:2]==[width,height]
                      and abs(row['during'][2]-math.radians(deg))<1e-6 and row['during'][3] is True
                      and all(np.shape(row[k])==(12,) and np.allclose(row[k],matrix,atol=1e-12,rtol=0.)
                              for k in ('main','pose')),'unbound camera')
                clock = row['clock']
                check(len(clock)==5 and all(math.isfinite(v) for v in clock) and clock==sorted(clock)
                      and 0.<1000*(clock[-1]-clock[0])<=row['host_ns']*1.e-6+2.,'invalid shutter times')
                images = frame(row,OUT/slot)
                pixels[mode] = images
                triplet[mode] = dict(total=1000*(clock[-1]-clock[0]),render=1000*(clock[2]-clock[1]),
                                     read=1000*(clock[3]-clock[2]),seq=seq)
            changed = {mode:[int(np.count_nonzero(a!=b)) for a,b in zip(pixels['switch'],pixels[mode],strict=True)]
                       for mode in ('resident','warm')}
            records.append(dict(tag=tag,role=role,first=order.index('resident')<order.index('switch'),
                                changed=changed,ms=triplet))
    return records


def summary(rows):
    check(list(rows)==SLOTS,'incomplete slots')
    records = [r for slot in rows.values() for r in slot['samples']]
    ok = all(slot['physical']['passed'] for slot in rows.values())
    check(len(records)==64 and all([(r['tag'],r['role']) for r in e['samples']]==
          [(tag,role) for tag in ROLES for role in VIEWS] for e in rows.values()),'unbalanced records')
    def average(records):
        return {mode:{k:mean(x['ms'][mode][k] for x in records) for k in ('total','render','read')}
                for mode in MODES}
    profiles = {}
    for role in VIEWS:
        selected = [r for r in records if r['role']==role]
        for test in (True,False):
            block = [r for r in selected if r['first'] is test]
            check(15<=len(block)<=17,'unbalanced timing order')
            values = average(block)
            key = role+('_resident_first' if test else '_switch_first')
            profiles[key] = dict(count=len(block),ms=values,faster=values['resident']['total']<values['switch']['total'])
    faster = all(t['faster'] for t in profiles.values())
    exact = {mode:sum(r['changed'][mode]==[0,0] for r in records) for mode in ('resident','warm')}
    identical = all(v==64 for v in exact.values())
    return dict(physical=ok,steps=828,visits=32,triplets=64,measured=192,priming=64,
                exact=exact,faster=faster,profiles=profiles,mean_ms=average(records),
                passed=ok and identical and faster,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and seal()==read(OUT/'lock.json'),'changed archive')
    batch = read(OUT/'registration.json')
    check(registration()==batch,'modified sources')
    records,calibration = {},{}
    with patch.multiple(physical,OUT=OUT,stable_poses=poses):
        for slot in SLOTS:
            mechanical = physical.one(batch,slot,calibration)
            records[slot] = dict(physical=mechanical,samples=samples(slot,read(OUT/slot/'run.json')['stops']))
    report = summary(records)
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--interface',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.interface:
        preflight(args)
    else:
        check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
        if args.score:
            score(args.score)
        else:
            folder = DATA/(ID+'_stopped')
            check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>8<<30
                  and sha(folder/'check.json')==args.collect and read(folder/'check.json')['exited']
                  and read(folder/'check.json')['start']==sha(folder/'start.json'),'missing preflight or space')
            batch = registration()
            check(read(folder/'start.json')==batch,'different preflight')
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
