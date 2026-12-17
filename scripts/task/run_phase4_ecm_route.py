"""Time alternating complete ECM movement commands on four closed, unprinted development replays."""
from functools import partial
from pathlib import Path
import shutil
from statistics import mean,median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_ecm_interference as evidence
import phase4_guard_recovery as source
import run_phase4_ecm_separation as parent
from run_phase4_ecm_separation import (ROOT,HOME,DATA,read,sha,check,emit,pilot,scene,physical,pairs,
                                       prior,PLAIN,SLOTS,ROLES,previous)
from run_phase4_ecm_groups_v2 import TARGET,HOME_VIEW

ID = 'phase4_ecm_route_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = Path(__file__).with_name('phase4_ecm_route.lua')
BASE = HOME/evidence.ID
PIN = '29513d0b36b944333a37b208d871925960a92a25d99a729805a317bcde3881a6'
PROOF = HOME/'phase4_guard_work_v1/source_check/proof.json'


def extension(parity):
    check(type(parity) is int and parity in (0,1,2),'invalid routing')
    raw = parent.script()
    prepare = raw[raw.index('    local reference=assert(collisionFree)'):raw.index('    function phase4GroupBegin')]
    extent = raw[raw.index('    local function extent('):raw.index('    local function measure(')]
    line, = [s.strip() for s in raw.splitlines() if s.strip().startswith('if u[4]>=v[1]')]
    check(line.endswith(' then'),'unexpected operator')
    code = LUA.read_text(encoding='ascii')
    for key,val in dict(PARITY=str(parity),PREPARE=prepare,EXTENT=extent,OVERLAP=line[3:-5]).items():
        token = '@'+key+'@'
        check(code.count(token)==1,'unbound routing')
        code = code.replace(token,val)
    return code


def staged(native,kind,parity):
    pins = read(PROOF)['controllers']
    check(kind=='stock' and source.digest(native)==pins['native'],'changed native')
    stock = PLAIN(native,kind)
    check(source.digest(stock)==pins['original'],'changed stock')
    return stock+'\n'+extension(parity)


def registration():
    report,start,lock = [read(BASE/(k+'.json')) for k in ('summary','start','lock')]
    check(sha(BASE/'summary.json')==PIN and report['passed'] and report['pairs']==779
          and report['lock']==sha(BASE/'lock.json') and report['scores']==sha(BASE/'scores.json')
          and lock['start']==sha(BASE/'start.json') and lock['frames']==sha(BASE/'frames.json')
          and start==evidence.registration(),'unverified mesh interference')
    proof = read(PROOF)
    versions = source.verify_proof(proof)
    native = scene.simtools.refreshed_controller_source(proof['prefix']+source.MARK,tissue=True)
    controllers = [source.digest(staged(native,'stock',i)) for i in range(3)]
    batch = parent.registration()
    check(batch==read(evidence.BASE/'registration.json'),'changed original experiment')
    files = [Path(__file__),LUA,Path(source.__file__),PROOF,source.SNAP]
    files += [BASE/(k+'.json') for k in ('summary','start','lock','frames','scores')]
    sources = batch['acquisition_sources']
    sources.update(start['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed controller')
    batch.update(stage=ID,comparison=dict(controllers=controllers,versions=versions,mesh=PIN,paired=evidence.PIN,
           pairs=779,objects=79,skin=10,pad_m=parent.geometry.PAD,authority=False,qualification=False,
           design='Same four closed, unprinted P1 mechanical replays, no images, new draws or cuts. '
                  'Alternate original and filtered collision lists by whole WORK/REVIEW/WORK trip. '
                  'Even slots start filtered, odd slots start original. All other routes stay native. '
                  'Preserve order, skin tests, nine steps each way, rejection and original rollback. '
                  'Require all 828 physical steps and all poses preserved and every filtered list '
                  'reconstructed independently from live transforms. Include cold binding and full '
                  'host motion commands, exclude post-command evidence transfer and station checks. '
                  'Require lower mean summed command times overall and in both slot orders. Report '
                  'controller RPC separately. No 200 ms claim, qualification or motion release.'))
    return batch


def sweep(trial,tag,seed,cfg,row):
    w,p = trial.w,trial.port
    stamp,q,jaws = w.sim.getSimulationTime(),p.q().copy(),p.grip().copy()
    initial,sensor = w.camera(),w.cam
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
        timing = w.timing.setdefault('call:setRCMTarget',[])
        n = len(timing)
        t0 = perf_counter_ns()
        ok = w.command(w.view,*pose,n=0)
        duration = perf_counter_ns()-t0
        check(len(timing)==n+1,'missing controller clock')
        proof = w.call('phase4RouteEvidence')
        R,t = w.camera()
        row['stations'].append(dict(pose=pose,cam_R=R.tolist(),cam_t=t.tolist(),command_ns=duration,
                                    rpc_s=timing[n],proof=proof,accepted=ok))
        check(ok and len(proof['rows'])==9,'refusal or missing interpolation '+str(proof.get('fault')))
        guard(pose)
    check(prior.same_pose(initial,back:=w.camera()),'changed WORK pose')
    row.update(return_R=back[0].tolist(),return_t=back[1].tolist())


def worker(port,jobs):
    results = {}
    for job in jobs:
        fn = partial(staged,parity=SLOTS.index(job[0].challenge)%2)
        with patch.object(pairs.plain,'stage',fn),patch.object(prior,'sweep',sweep):
            results.update(prior.worker(port,[job]))
    return results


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
            check(view['pose']==expected and view['accepted'] is True and view['proof']['accepted'] is True,
                  'invalid camera')
            pose = physical.validate_camera(view)
            ref = home if expected==HOME_VIEW else calibration.setdefault('review',pose)
            largest = max(largest,physical.distance(ref,pose))
    distinct = physical.distance(home,calibration['review'])>1.e-8
    return dict(max_matrix_delta=largest,max_return_delta=returned,distinct=distinct,
                stable=distinct and max(largest,returned)<=1.e-8)


def measurements(stops,parity):
    check(list(stops)==list(ROLES) and parity in (0,1),'wrong route')
    model = parent.topology()
    skin = [i for i,e in enumerate(parent.catalog()[1],1) if 'Patient_Skin' in e]
    check(len(skin)==10,'wrong direct set')
    trips = []
    for i,stop in enumerate(stops.values()):
        filtered = (i+parity)%2==0
        count = 0
        times,calls = [],[]
        for j,(view,target) in enumerate(zip(stop['stations'],(TARGET,HOME_VIEW),strict=True)):
            data = view['proof']
            check(view['pose']==target and view['accepted'] is True and data['accepted'] is True
                  and data['stamp']==stop['stamp'] and data['serial']==2*i+j+1 and data['forward'] is (j==0)
                  and data['filtered'] is filtered and 'fault' not in data and len(data['rows'])==9,
                  'incomplete route')
            for sample in data['rows']:
                check(sample['accepted'] is True,'veto')
                if filtered:
                    expected = sorted(skin+parent.selection(sample['matrices'],model))
                    check(sorted(sample['selection'])==expected,'wrong pair selection')
                    count += len(expected)
                else:
                    check(sample==dict(accepted=True),'native changed')
                    count += 779
            t,c = view['command_ns']*1.e-6,view['rpc_s']*1000
            check(np.isfinite(t) and 0<c<=t,'invalid clocks')
            times.append(t)
            calls.append(c)
        trips.append(dict(role=ROLES[i],filtered=filtered,retained=count,commands_ms=times,rpc_ms=calls))
    return trips


def summary(scores):
    check(list(scores)==SLOTS,'incomplete slots')
    subsets = [[],[]]
    for k,slot in enumerate(scores.values()):
        check([t['role'] for t in slot['trips']]==list(ROLES),'missing stops')
        for i,t in enumerate(slot['trips']):
            check(t['filtered'] is ((i+k)%2==0) and len(t['commands_ms'])==len(t['rpc_ms'])==2
                  and all(np.isfinite(v) and 0<c<=v for c,v in zip(t['rpc_ms'],t['commands_ms']))
                  and (180<=t['retained']<=14022 if t['filtered'] else t['retained']==14022),
                  'bad trip')
            subsets[k%2].append(t)
    def compare(trips):
        def stats(group):
            values = [sum(t['commands_ms']) for t in group]
            return dict(n=len(group),mean=mean(values),median=median(values),minimum=min(values),
                        maximum=max(values),rpc_mean=mean(sum(t['rpc_ms']) for t in group))
        return {key:stats([t for t in trips if t['filtered'] is flag])
                for key,flag in [('native',False),('filtered',True)]}
    full = subsets[0]+subsets[1]
    overall,first,second = map(compare,(full,*subsets))
    faster = all(g['native']['mean']>g['filtered']['mean'] for g in (overall,first,second))
    valid = all(r['physical']['passed'] for r in scores.values())
    return dict(states=576,filtered_states=288,visits=len(full),trajectory_steps=828,
                retained=sum(t['retained'] for t in full if t['filtered']),physical=valid,
                overall_ms=overall,filtered_first_ms=first,native_first_ms=second,faster_in_both=faster,
                passed=valid and faster,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==seal(),'unsealed evidence')
    batch = read(OUT/'registration.json')
    check(batch==registration(),'changed setup')
    scores = {}
    with patch.multiple(physical,OUT=OUT,stable_poses=poses):
        calibration = {}
        for i,name in enumerate(SLOTS):
            mechanical = physical.one(batch,name,calibration)
            log,r = [read(OUT/name/(k+'.json')) for k in ('run','result')]
            check(r['controller_sha256']==r['physics_sha256']==batch['comparison']['controllers'][i%2],
                  'wrong controller')
            scores[name] = dict(physical=mechanical,trips=measurements(log['stops'],i%2))
    report = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong directories')
    if args.score:
        score(args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F folders')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
