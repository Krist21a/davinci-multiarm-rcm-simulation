"""One write-once, fixed-denominator qualification of the narrow optical veto."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import run_phase4_shear_probe as live
from run_phase4_shear_probe import ROOT,check,read,sha,dev,pilot
import phase4_shear_check as measured
import phase4_qualification_score as scoring

blind,acquisition,put = dev.blind,dev.acquisition,dev.put
ID = 'phase4_narrow_qualification_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
PLAN = HOME/'schedule.json'
PILOT = ROOT/'validation/task/phase4_shear_probe_v1'
GROUP = 'qualification'
LOW = 4120000
BANDS = [.0005,.0001,.0015,None]
RESERVE = 12*1024**3


def roster():
    policy = read(SPEC)
    seeds,spans,prior,_,files = dev.history()
    for row in read(dev.PLAN)['jobs']:
        prior.add(tuple(row['preload_um']))
        seeds.add(row['seed'])
    check(set(map(tuple,read(live.SPEC)['preload_um']))<=prior,'preflight missing')
    check(not seeds.intersection(range(LOW,LOW+1600)) and
          [(a,b) for a,b in spans if a<LOW+1600 and b>LOW]==[(4100000,4140000)],'range collision')

    def rank(domain,point):
        return sha256(f"{policy['salt']}/{domain}/{point}".encode('ascii')).digest()

    pool = [(a,b) for a in range(166,200) for b in range(178,200) if a!=b and (a,b) not in prior]
    draw = sorted(pool,key=lambda x:rank('draw',x))[:300]
    paired = set(sorted(draw,key=lambda x:rank('pair',x))[:100])
    jobs = []
    for i,point in enumerate(draw):
        for j,band in enumerate(BANDS):
            offsets = [.50]
            if point in paired:
                offsets.append(.36)
                if rank('order',(point,j))[0]%2:
                    offsets.reverse()
            for side,offset in enumerate(offsets):
                jobs.append(dict(index=len(jobs),family=i,split=GROUP,name=f'probe_{j}_{side}',
                                 preload_um=list(point),band_m=band,offset_mm=offset,seed=LOW+len(jobs)))
    check(len(draw)==policy['families']==300 and len(paired)==policy['paired']==100
          and len(jobs)==policy['episodes']==1600 and policy['range']==f'{LOW}..{LOW+1599}'
          and policy['id']==ID,'changed design')
    return dict(protocol=policy,source_inventory=files,pool=len(pool),jobs=jobs,guide_order=BANDS)


def schedule(a):
    reg = roster()
    spec = reg['protocol']
    shear = read(PILOT/'summary.json')
    lock = read(PILOT/'lock.json')
    check(sha(live.SUMMARY)==spec['development'] and sha(dev.MODEL)==spec['model']
          and sha(PILOT/'summary.json')==spec['shear'] and shear['passed']
          and shear['source']==sha(Path(measured.__file__)) and shear['plan']==sha(PILOT/'plan.json')
          and shear['lock']==sha(PILOT/'lock.json') and lock['start']==sha(PILOT/'start.json')
          and len(lock['files'])==4 and all(sha(PILOT/(n+'.json'))==h for n,h in lock['files'].items())
          and live.register(a.build,a.height)==read(PILOT/'plan.json'),'changed predecessor')
    dev.predecessors(a.training)
    measured.prior_clouds(a.training,a.evaluation)
    batch = live.template(a.build,a.height)
    check(batch['acquisition']['bands_m']==BANDS,'wrong fixture')
    paths = [SPEC,Path(__file__),Path(scoring.__file__),PILOT/'summary.json',PILOT/'lock.json',
             PILOT/'plan.json',Path(dev.models.__file__),Path(dev.receipt.__file__)]
    reg.update(build=batch['build'],height=batch['height'],sources={
        **batch['acquisition_sources'],**batch['mechanical_sources'],**blind.source_pins(),
        **dev.audit.pins(),**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}})
    check(all(sha(ROOT/f)==h for f,h in reg['sources'].items()),'source changes')
    return reg


def slots(reg,i):
    group = {r['name']:r for r in reg['jobs'] if r['family']==i}
    check(len(group) in (4,8) and list(group)==blind.NAMES[::8//len(group)],'wrong family')
    return group


def family_plan(build,height,reg,i):
    batch = deepcopy(live.template(build,height))
    rows = slots(reg,i)
    for k in ('cases','probes','placements','offsets'):
        batch[k] = {n:batch[k][n] for n in rows}
    pins = batch['joint']['preload_sha256']
    batch['joint']['preload_sha256'] = {n:pins[n] for n in rows}
    for n,r in rows.items():
        job = batch['probes'][n]
        check(job['band']==r['band_m'] and batch['placements'][n]['offset_mm']==-.0625,'fixture drift')
        targets = dict(zip(live.ARMS,r['preload_um'],strict=True))
        job.update(index=r['index'],seed=r['seed'],offset_mm=r['offset_mm'],
                   actual_um=targets,along_um={k:live.along(v) for k,v in targets.items()})
    batch.update(stage=ID,family=i,split=GROUP,schedule_sha256=sha(PLAN))
    return batch


def free_space(root,n):
    check(shutil.disk_usage(root).free>RESERVE+n*110*1024**2,'storage reserve')


def start_record(pin):
    return dict(schedule=pin,model=sha(dev.MODEL),families=list(range(300)),source=sha(Path(__file__)))


def acquire(a,reg):
    check(not a.out.exists() and a.workers==4 and a.out.resolve().drive.upper()=='F:'
          and a.stage_dir.resolve().drive.upper()=='F:','expected new external storage')
    free_space(a.out.parent,1600)
    a.out.mkdir()
    put(a.out/'start.json',start_record(a.pin))

    def collect(args,plan,worker):
        free_space(a.out,len(plan['cases']))
        pilot.collect(args,plan,worker)
        free_space(a.out,0)

    with patch.multiple(acquisition,REGISTER=PLAN,live=live,family_plan=family_plan,
                        pilot=SimpleNamespace(collect=collect)):
        last = acquisition.acquire(a,reg,GROUP,list(range(300)))
    put(a.out/'finish.json',dict(start=sha(a.out/'start.json'),chain=last))


def chain(a):
    """Check receipts only. No run, outcome or structural file opens here."""
    check(read(a.out/'start.json')==start_record(a.pin),'wrong launch')
    files = {}
    previous = a.pin
    for i in range(300):
        n = f'family_{i:03d}'
        f = a.out/GROUP/n/'acquired.json'
        r = read(f)
        check(r['family']==i and r['split']==GROUP and r['previous']==previous and
              r['schedule']==a.pin and r['complete'],'incomplete acquisition')
        previous = files[n] = sha(f)
    check(read(a.out/'finish.json')==dict(start=sha(a.out/'start.json'),chain=previous),'broken chain')
    return files


def identity(a,files):
    return dict(schedule=a.pin,model=sha(dev.MODEL),sources=blind.source_pins(),files=files,
                finish=sha(a.out/'finish.json'),codec=sha(Path(live.codec.__file__)))


def predict(a,reg,files,out):
    out.mkdir(parents=True,exist_ok=False)
    manifest = {}
    for i,n in enumerate(files):
        names = list(slots(reg,i))
        with patch.object(blind,'NAMES',names):
            manifest[n] = blind.sensor_manifest(a.out/GROUP/n)
    check(len({h for m in manifest.values() for h in m.values()})==16000,'repeated exposure')
    put(out/'start.json',dict(identity(a,files),manifest=manifest))
    model = read(dev.MODEL)
    pins = {}
    with blind.ipc.channel(model['models'],model['selection']) as camera:
        for i,n in enumerate(files):
            names = list(slots(reg,i))
            with patch.multiple(blind,NAMES=names,exposure=live.codec.exposure):
                result = blind.family(camera,a.out/GROUP/n,manifest[n])
            put(out/(n+'.json'),result)
            pins[n] = sha(out/(n+'.json'))
            print('bound',n,flush=True)
    put(out/'lock.json',dict(start=sha(out/'start.json'),files=pins))


def verified(a,reg,files,out):
    start,lock = read(out/'start.json'),read(out/'lock.json')
    manifest = start.pop('manifest')
    check(start==identity(a,files) and lock['start']==sha(out/'start.json')
          and list(lock['files'])==list(manifest)==list(files),'missing prediction lock')
    exposures = set()
    for i,n in enumerate(files):
        p = out/(n+'.json')
        check(sha(p)==lock['files'][n],'changed prediction')
        result = read(p)
        check(list(result)==list(slots(reg,i)) and all(list(v)==blind.SHOTS for v in result.values())
              and {k+'/'+key:row['sha256'] for k,v in result.items() for key,row in v.items()}
              ==manifest[n],'unbound first look')
        exposures.update(manifest[n].values())
    check(len(exposures)==16000,'missing exposures')
    return sha(out/'lock.json')


def run(a):
    reg = schedule(a)
    if a.action=='register':
        HOME.mkdir(exist_ok=False)
        put(PLAN,reg)
        print('registered',len(reg['jobs']),sha(PLAN))
        return
    check(a.pin==sha(PLAN) and reg==read(PLAN),'registration changed')
    if a.action=='verify':
        for i in range(300):
            b = family_plan(a.build,a.height,reg,i)
            check(b['schedule_sha256']==a.pin and list(b['cases'])==list(b['probes'])
                  and all(b['probes'][n]['seed']==r['seed'] for n,r in slots(reg,i).items()),'slot mismatch')
        free_space(a.out.parent,1600)
        print('verified',len(reg['jobs']),a.pin)
    elif a.action=='acquire':
        acquire(a,reg)
    else:
        files = chain(a)
        out = a.out/'analysis/pred'
        if a.action=='predict':
            predict(a,reg,files,out)
            print('locked',sha(out/'lock.json'))
        else:
            seal = verified(a,reg,files,out)
            scoring.audit(a,reg,files,out,seal,family_plan)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('action',choices=('register','verify','acquire','predict','audit'))
    p.add_argument('--pin')
    for k in ('build','height','training','evaluation'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
