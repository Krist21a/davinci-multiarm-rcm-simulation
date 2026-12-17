"""Attribute ECM command time without changing poses, collision tests, observations or rollback."""
from pathlib import Path
import shutil
from statistics import mean,median
from unittest.mock import patch

import numpy as np

import run_phase4_ecm_route as route
from run_phase4_ecm_route import (ROOT,HOME,DATA,read,sha,check,emit,pilot,scene,physical,source,
                                    SLOTS,ROLES,PROOF,staged as original,extension as baseline)

ID = 'phase4_ecm_profile_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
BASE = HOME/route.ID
PIN = '67ef575cd2102efd24d4c34384b69f39862b7c38f32cda3acd24a642d4b69c0b'
FIELDS = ('binding','boxes','selection','direct','remaining')


def instrument(text):
    """Add timestamps and a separate receipt. Do not change expressions in the actual checks."""
    def insert(marker,before='',after=''):
        nonlocal text
        check(text.count(marker)==1,'ambiguous profiler location')
        text = text.replace(marker,before+marker+after)
    insert('    local function filtered(a)\n',after='        local started=sim.getSystemTime()\n')
    insert('        local b,matrices={},{}',before='        local bound=sim.getSystemTime()\n')
    insert('        local kept,selection={},{}',before='        local boxed=sim.getSystemTime()\n')
    insert('        local ok=reference(proxy)',before='        local selected=sim.getSystemTime()\n',
           after="""
        active.clock[#active.clock+1]={started,bound,boxed,selected,sim.getSystemTime()}""")
    insert('            local ok=reference(a)',before='            local started=sim.getSystemTime()\n',
           after="""
            active.clock[#active.clock+1]={started,started,started,started,sim.getSystemTime()}""")
    insert('        local accepted=native(index,yaw,pitch,insertion)',
           before='        active.clock={}\n        active.begin=sim.getSystemTime()\n',
           after='\n        active.finish=sim.getSystemTime()')
    return text


def staged(native,kind,parity):
    raw = original(native,kind,parity)
    suffix = baseline(parity)
    check(raw.endswith(suffix),'wrong controller extension')
    return raw[:-len(suffix)]+instrument(suffix)


def registration():
    r = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and r['passed'] and r['physical'] and r['states']==576
          and sha(BASE/'scores.json')==r['scores'] and sha(BASE/'lock.json')==r['lock']
          and read(BASE/'lock.json')==route.seal(),'missing closed route verification')
    batch = route.registration()
    check(batch==read(BASE/'registration.json'),'different route')
    proof = read(PROOF)
    native = scene.simtools.refreshed_controller_source(proof['prefix']+source.MARK,tissue=True)
    files = [Path(__file__),Path(route.__file__),route.LUA]
    for key in ('registration','outcomes','lock','scores','summary'):
        path = BASE/(key+'.json')
        check(sha(path)==sha(route.OUT/path.name),'changed control')
        files.append(path)
    sources = batch['acquisition_sources']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different sources')
    batch['stage'] = ID
    batch['comparison'].update(parent=PIN,controllers=[source.digest(staged(native,'stock',i)) for i in range(3)],
        design='Diagnostic only, on all four existing unprinted P1 closed trajectories. No camera frames, '
               'draws, cutting, feedback change or release. Alternate filtered and native commands in '
               'the registered order. Require exact original station, step, veto, route selection and '
               'physics checks for all 32 trips. Retain full host and RPC clocks. Attribute the time '
               'inside each of 64 live controller calls to bindings, all current shape extents, selection, '
               'original direct collision calls and the remaining native work including IK. Require nine '
               'ordered disjoint sets of timestamps per command. Use complete sums and report the clock '
               'resolution. Do not infer an excursion latency or a performance gain from a component.')
    return batch


def worker(port,jobs):
    with patch.object(route,'staged',staged):
        return route.worker(port,jobs)


def seal():
    with patch.object(route,'OUT',OUT):
        return route.seal()


def split(proof,rpc_s):
    timeline = np.asarray(proof['clock'],dtype=float)
    start,end = proof['begin'],proof['finish']
    check(timeline.shape==(9,5) and np.isfinite(timeline).all() and np.isfinite([start,end,rpc_s]).all()
          and 0.<end-start<=rpc_s+.00101 and start<=timeline[0,0] and timeline[-1,-1]<=end
          and np.all(np.diff(timeline.ravel())>=0.),'unbound or overlapping intervals')
    columns = np.diff(timeline,axis=1).sum(axis=0)
    residual = end-start-float(columns.sum())
    check(residual>=-1.e-9 and (proof['filtered'] or not columns[:3].any()),'unassigned clocks')
    return dict(zip(FIELDS,[float(t)*1000. for t in (*columns,max(0.,residual))],strict=True),
                total=(end-start)*1000.)


def measurements(stops,parity):
    trips = route.measurements(stops,parity)
    for trip,stop in zip(trips,stops.values(),strict=True):
        trip['costs'] = [split(s['proof'],s['rpc_s']) for s in stop['stations']]
    return trips


def summarize(rows):
    r = route.summary(rows)
    trips = [t for item in rows.values() for t in item['trips']]
    for t in trips:
        check(len(t['costs'])==2,'missing measurement')
        for c,rpc in zip(t['costs'],t['rpc_ms'],strict=True):
            check(set(c)==set(FIELDS)|{'total'} and all(np.isfinite(v) and v>=0. for v in c.values())
                  and 0.<c['total']<=rpc+1.01 and abs(sum(c[k] for k in FIELDS)-c['total'])<1.e-6
                  and (t['filtered'] or all(c[k]==0. for k in FIELDS[:3])),'unbalanced clocks')
    groups = {}
    for flag,key in ((False,'native'),(True,'filtered')):
        records = [t for t in trips if t['filtered'] is flag]
        check(len(records)==16,'missing trips')
        groups[key] = {}
        for field in (*FIELDS,'total'):
            series = [sum(c[field] for c in t['costs']) for t in records]
            groups[key][field] = dict(mean=mean(series),median=median(series),minimum=min(series),maximum=max(series))
    check(r['physical'] and r['visits']==32,'incomplete physical evidence')
    return dict(r,profile_ms=groups,profile_complete=True,commands=64,passed=r['physical'],
                purpose='diagnostic only',clock_allowance_ms=1.01)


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
                  'wrong profiled controller')
            scores[name] = dict(physical=mechanical,trips=measurements(log['stops'],i%2))
    report = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:{n:round(v['mean'],3) for n,v in g.items()} for k,g in report['profile_ms'].items()},flush=True)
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
