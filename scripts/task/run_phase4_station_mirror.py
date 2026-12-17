"""Measure a separate, reverse-order station witness under the original closed ECM checks."""
from pathlib import Path
import re
import shutil
from statistics import median,mean
from time import monotonic,perf_counter_ns,sleep
from unittest.mock import patch

import numpy as np

import phase4_station_packet as packet
import run_phase4_ecm_route as route
from run_phase4_ecm_route import (ROOT,HOME,DATA,read,sha,check,emit,pilot,physical,pairs,prior,
                                    SLOTS,ROLES,HOME_VIEW,TARGET)

ID = 'phase4_station_mirror_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = Path(__file__).with_name('phase4_station_mirror.lua')
BASE = HOME/route.ID
PIN = '67ef575cd2102efd24d4c34384b69f39862b7c38f32cda3acd24a642d4b69c0b'
PROFILE = HOME/'phase4_ecm_profile_v1'
PROFILE_PIN = 'f37abe04bac39048a609fa5691834e35aec1564ddc80b76f03e0f8df8130209a'
CONTROL = HOME/'phase4_paired_optics_v1'
CONTROL_PIN = 'bd5b4dae4e79e1c83ed35783fee32813d9f7010873dbc96aa84dda0b8783232d'
KEYS = ('ctrl','cam','stamp','nonce','ids','grip','tips')


def registration():
    old = read(BASE/'summary.json')
    recorded = read(PROFILE/'summary.json')
    paired = read(CONTROL/'audit/summary.json')
    check(sha(BASE/'summary.json')==PIN and old['passed'] and old['physical'] and old['states']==576
          and sha(BASE/'scores.json')==old['scores'] and sha(BASE/'lock.json')==old['lock']
          and read(BASE/'lock.json')==route.seal(),'unverified route')
    check(sha(PROFILE/'summary.json')==PROFILE_PIN and recorded['physical'] and recorded['profile_complete']
          and sha(CONTROL/'audit/summary.json')==CONTROL_PIN and paired['pipeline']['timely']==0
          and paired['pipeline']['station']['compared']==14,'wrong timing reference')
    batch = route.registration()
    check(batch==read(BASE/'registration.json'),'changed original route')
    files = [Path(__file__),LUA,Path(packet.__file__),packet.SOURCE,Path(route.__file__)]
    for folder,names in ((BASE,('registration','outcomes','lock','summary','scores')),
                         (PROFILE,('summary',)),(CONTROL,('audit/summary',))):
        for name in names:
            p = folder/(name+'.json')
            check(sha(p)==sha(DATA/p.relative_to(HOME)),'different archive')
            files.append(p)
    sources = batch['acquisition_sources']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    batch.update(stage=ID)
    batch['comparison'].update(parent=PIN,profile=PROFILE_PIN,control=CONTROL_PIN,
        design='Four original closed P1 support histories with unchanged commands, route tests, safety '
               'and motion checks. At each of 32 WORK and 32 REVIEW stations, take the original packed '
               'reading, then compare two fresh readbacks against it, alternating order by slot and '
               'stop in both views. One readback uses ordinary separate calls. The other uses a distinct '
               'read-only Lua program, an independent transport and serial number, querying the native '
               'fields afresh in reverse order without access to the original packet. Fail on any '
               'disagreement before moving. Require full original route and mechanical equivalence, '
               '64/64 matching triplets, unique tokens, lower mean, median and positive median paired '
               'savings overall and per station and order. Include all reference query, clock and '
               'validation costs. No control changes, images, new draws, cut, qualification, new '
               'mechanical family, authority or claim of timely camera return.')
    return batch


def install(s,path,name):
    check(s.getSimulationState()==s.simulation_stopped,'station installation during movement')
    handle = s.createScript(s.scripttype_customization,path.read_text(encoding='ascii'),0,'lua')
    deadline = monotonic()+10.
    while True:
        try:
            ok = s.callScriptFunction(name,handle)
            break
        except Exception:
            if monotonic()>=deadline:
                raise
            sleep(.1)
    check(ok is True and s.getSimulationState()==s.simulation_stopped,'station not ready')
    return handle


class World(pairs.screen.UncutWorld):
    def start(self):
        self.primary_reader = install(self.sim,packet.SOURCE,'stationReady')
        self.mirror_reader = install(self.sim,LUA,'mirrorReady')
        check(self.primary_reader!=self.mirror_reader,'aliased scripts')
        super().start()


def witness(s,handle,req,serial):
    check(type(serial) is int and serial>0 and s.getSimulationTime()==req['stamp'],'stale witness')
    observed,row = s.callScriptFunction('stationMirror',handle,*(req[k] for k in KEYS),serial)
    check(type(observed) is int and observed==serial and s.getSimulationTime()==req['stamp'],
          'misordered witness')
    return row


def compare(w,stamp,serial,first):
    s = w.sim
    check(len({w.primary_reader,w.mirror_reader,w.ctrl,w.cam})==4 and s.getSimulationTime()==stamp,'unbound station')
    req = packet.request(w,stamp)
    primary = s.callScriptFunction('stationPacket',w.primary_reader,*(req[k] for k in KEYS))
    digest = packet.validate(req,primary)
    check(s.getSimulationTime()==stamp,'stale primary station')
    costs,refs = {},{}
    order = ('mirror','ordinary') if first else ('ordinary','mirror')
    for label in order:
        start = perf_counter_ns()
        row = witness(s,w.mirror_reader,req,serial) if label=='mirror' else packet.ordinary(w,req)
        value = packet.validate(req,row)
        check(row==primary and digest==value,'different station witness')
        costs[label] = perf_counter_ns()-start
        refs[label] = value
    check(s.getSimulationTime()==stamp,'simulation moved during comparison')
    return dict(stamp=stamp,serial=serial,nonce=req['nonce'],digest=digest,refs=refs,ns=costs,order=list(order),
                scripts=[w.primary_reader,w.mirror_reader],matrix=primary['matrix'])


def sweep(trial,tag,seed,cfg,row):
    w,p = trial.w,trial.port
    stamp,q,jaws = w.sim.getSimulationTime(),p.q().copy(),p.grip().copy()
    initial,sensor = w.camera(),w.cam
    index = ROLES.index(tag)
    check(len(trial.raw)==cfg['steps'][index] and cfg['poses'][:2]==[HOME_VIEW,TARGET],
          'unexpected closed stop')
    def guard(pose):
        check(w.sim.getSimulationTime()==stamp and np.array_equal(p.q(),q) and np.array_equal(p.grip(),jaws)
              and p.safe() and p.closed() and not p.closures and w.cam==sensor and w.far==.30
              and not w.markers and w.audit_plain()==trial.r['plain']
              and np.allclose(w.target_of(w.view),pose,atol=1.e-6,rtol=0.),'changed hold')
    guard(HOME_VIEW)
    row.update(stamp=stamp,steps=len(trial.raw),sensor=sensor,q=q.tolist(),jaws=jaws.tolist(),stations=[],checks=[])
    for leg,pose in enumerate((TARGET,HOME_VIEW)):
        first = (SLOTS.index(w.args.challenge)+index+leg)%2==0
        row['checks'].append(compare(w,stamp,2*index+leg+1,first))
        timing = w.timing.setdefault('call:setRCMTarget',[])
        n = len(timing)
        t0 = perf_counter_ns()
        ok = w.command(w.view,*pose,n=0)
        duration = perf_counter_ns()-t0
        check(len(timing)==n+1,'missing command clock')
        proof = w.call('phase4RouteEvidence')
        R,t = w.camera()
        row['stations'].append(dict(pose=pose,cam_R=R.tolist(),cam_t=t.tolist(),command_ns=duration,
                                    rpc_s=timing[n],proof=proof,accepted=ok))
        check(ok and len(proof['rows'])==9,'refused camera step')
        guard(pose)
    check(prior.same_pose(initial,back:=w.camera()),'changed home pose')
    row.update(return_R=back[0].tolist(),return_t=back[1].tolist())


def worker(port,jobs):
    with patch.object(pairs.screen,'UncutWorld',World),patch.object(route,'sweep',sweep):
        return route.worker(port,jobs)


def seal():
    with patch.object(route,'OUT',OUT):
        return route.seal()

def measurements(stops,parity):
    trips = route.measurements(stops,parity)
    for stop,trip in zip(stops.values(),trips,strict=True):
        home = np.asarray(stop['return_R']),np.asarray(stop['return_t'])
        target = physical.validate_camera(stop['stations'][0])
        for record,pose in zip(stop['checks'],(home,target),strict=True):
            matrix = np.asarray(record['matrix']).reshape(3,4)
            check(prior.same_pose((matrix[:,:3],matrix[:,3]),pose),'wrong witness camera')
        trip.update(checks=stop['checks'],stamp=stop['stamp'])
    return trips


def stats(records,n):
    check(len(records)==n and n>0,'unbalanced order')
    old = [r['ns']['ordinary']*1.e-6 for r in records]
    new = [r['ns']['mirror']*1.e-6 for r in records]
    gains = [a-b for a,b in zip(old,new,strict=True)]
    return dict(n=n,ordinary_mean_ms=mean(old),mirror_mean_ms=mean(new),
                ordinary_median_ms=median(old),mirror_median_ms=median(new),
                paired_median_ms=median(gains),wins=sum(x>0 for x in gains),
                faster=mean(new)<mean(old) and median(new)<median(old) and median(gains)>0)


def summarize(scores):
    motion = route.summary(scores)
    check(motion['physical'] and motion['states']==576 and motion['filtered_states']==288
          and motion['visits']==32 and motion['retained']==16920,'incomplete physical evidence')
    tokens,rows = set(),[]
    for k,slot in enumerate(scores.values()):
        scripts = slot['trips'][0]['checks'][0]['scripts']
        check(len(scripts)==2 and len(set(scripts))==2 and all(type(x) is int and x>=0 for x in scripts),
              'aliased readers')
        for i,trip in enumerate(slot['trips']):
            for leg,(record,view) in enumerate(zip(trip['checks'],('work','review'),strict=True)):
                order = ['mirror','ordinary'] if (k+i+leg)%2==0 else ['ordinary','mirror']
                token,digest = record['nonce'],record['digest']
                check(re.fullmatch('[a-f0-9]{32}',token) and token not in tokens
                      and re.fullmatch('[a-f0-9]{64}',digest)
                      and record['scripts']==scripts and record['serial']==2*i+leg+1
                      and record['order']==order and np.isfinite(trip['stamp'])
                      and record['stamp']==trip['stamp'] and record['refs']==dict.fromkeys(order,digest)
                      and set(record['ns'])==set(order)
                      and all(type(x) is int and x>0 for x in record['ns'].values())
                      and np.shape(record['matrix'])==(12,) and np.isfinite(record['matrix']).all(),
                      'unverified station read')
                tokens.add(token)
                rows.append((view,order[0],record))
    groups = {}
    for view in ('work','review',None):
        for first in ('mirror','ordinary',None):
            name = '_'.join(s for s in (view,first) if s) or 'all'
            samples = [r for v,f,r in rows if view in (None,v) and first in (None,f)]
            groups[name] = stats(samples,16*(1+(view is None))*(1+(first is None)))
    return dict(motion,**groups,matched=len(tokens),passed=all(g['faster'] for g in groups.values()),
                purpose='station read comparison only',cuts=0,images=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==seal(),'different evidence')
    batch = read(OUT/'registration.json')
    check(batch==registration(),'changed setup')
    scores = {}
    with patch.multiple(physical,OUT=OUT,stable_poses=route.poses):
        calibration = {}
        for i,name in enumerate(SLOTS):
            mechanical = physical.one(batch,name,calibration)
            log,r = [read(OUT/name/(k+'.json')) for k in ('run','result')]
            check(r['controller_sha256']==r['physics_sha256']==batch['comparison']['controllers'][i%2],
                  'wrong controller')
            scores[name] = dict(physical=mechanical,trips=measurements(log['stops'],i%2))
    report = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['all'],report['passed'],flush=True)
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
