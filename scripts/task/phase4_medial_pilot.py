"""Independent optical surface experiment. Mechanical preflight and split evidence."""
from copy import copy,deepcopy
from pathlib import Path
import shutil
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import phase4_narrow_qualification as previous
from phase4_narrow_qualification import ROOT,live,check,read,sha,pilot,blind,put,dev,BANDS
import phase4_delta as delta
import phase4_family_archive as store
import phase4_medial_channel as sensor

audit = previous.measured
SPEC = ROOT/'config/task/phase4_medial_pilot_v1.json'
HOME = ROOT/'validation/task/phase4_medial_pilot_v1'
PLAN = HOME/'schedule.json'
FAILED = previous.HOME/'summary.json'
ARMS = live.ARMS
CAPTURE = live.clock.fixture
RESERVE = 12*1024**3


def shear(x):
    return 2*live.along(x)


class Trial(live.live.Trial):
    def target(self,arm,mm):
        nominal = super().target(arm,mm)
        pull = self.w.args.probe['actual_um'][arm]
        return nominal+2*live.displacement(mm,pull)*self.w.v

    def handoff(self,data):
        a = self.w.args
        self.r['along_um'] = {arm:shear(x) for arm,x in a.probe['actual_um'].items()}
        bg = delta.dictionary(a.out.parents[3]/'dictionary')
        encoder = delta.SensorArrays(bg,a.probe['seed'])
        with patch.object(CAPTURE.sensor,'np',encoder):
            super().handoff(data)
        check(encoder.index==10,'incomplete encoding')


def worker(port,jobs):
    with patch.object(CAPTURE.pairs,'PairTrial',Trial):
        return CAPTURE.speed.worker(port,jobs)


def sources(build,height):
    spec,failed = read(SPEC),read(FAILED)
    check(sha(FAILED)==spec['failure'] and failed['status']=='FAIL' and not failed['qualification']
          and sha(previous.PLAN)==failed['schedule'] and sha(previous.HOME/'refusals.json')==spec['diagnosis']
          and sha(previous.HOME/'audit.json')==failed['scoring'],'wrong predecessor')
    batch = live.template(build,height)
    check(batch['acquisition']['bands_m']==BANDS and batch['acquisition']['sigma_m']==.0005,
          'camera or guide drift')
    paths = [SPEC,FAILED,previous.PLAN,previous.HOME/'refusals.json',previous.HOME/'audit.json',
             Path(__file__),Path(previous.__file__),Path(previous.scoring.__file__),
             Path(delta.__file__),Path(store.__file__),Path(sensor.__file__),Path(sensor.surface.__file__)]
    pins = {**batch['acquisition_sources'],**batch['mechanical_sources'],**blind.source_pins(),
            **dev.audit.pins(),**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}}
    check(all(sha(ROOT/k)==v for k,v in pins.items()),'source drift')
    return dict(sources=pins,build=batch['build'],height=batch['height'],guide_order=BANDS,
                dictionary=delta.DICTIONARY,numpy=np.__version__)


def jobs(i,point,offsets,low):
    rows = {}
    for j,band in enumerate(BANDS):
        for k,value in enumerate(offsets[j]):
            check(value in (.36,.50),'unknown approach')
            slot = f'probe_{j}_{k}'
            rows[slot] = dict(band=band,offset_mm=value,seed=low+len(rows),
                              actual_um=dict(zip(ARMS,point,strict=True)),
                              along_um=dict(zip(ARMS,map(shear,point),strict=True)))
    return dict(family=i,jobs=rows)


def validate(rows,low,size):
    used,spans,_,_ = dev.dev.inventory()
    seeds = [j['seed'] for r in rows for j in r['jobs'].values()]
    check(seeds==list(range(low,low+size)) and not used.intersection(seeds)
          and all(b<=low or a>=low+size for a,b in spans),'seed collision')
    points = set()
    for row in rows:
        cases = row['jobs']
        check(len(cases) in (4,8) and list(cases)==blind.NAMES[::8//len(cases)],'missing slot')
        point, = {tuple(t['actual_um'][k] for k in ARMS) for t in cases.values()}
        check(point not in points and 166<=point[0]<=199 and 178<=point[1]<=199
              and point[0]!=point[1],'repeated family')
        points.add(point)
        for j,b in enumerate(BANDS):
            by_band = [t for n,t in cases.items() if n.startswith(f'probe_{j}_')]
            check(all(t['band']==b and t['along_um']=={k:shear(v) for k,v in t['actual_um'].items()}
                      for t in by_band) and sorted(t['offset_mm'] for t in by_band)
                  ==([.36,.50] if len(cases)==8 else [.50]),'wrong contrast')
    return points


def register(a):
    spec = read(SPEC)
    rows = [jobs(i,p,[[.50,.36][::1-2*((i+j)%2)] for j in range(4)],4200000+8*i)
            for i,p in enumerate(spec['corners_um'])]
    points = validate(rows,4200000,32)
    check({tuple(map(shear,p)) for p in points}=={(a,b) for a in (-12,12) for b in (-12,12)},'corners')
    return dict(sources(a.build,a.height),protocol=spec,groups=dict(pilot=rows))


def family(a,reg,part,row):
    b = deepcopy(live.template(a.build,a.height))
    slots = row['jobs']
    for field in ('cases','placements','offsets'):
        b[field] = {n:b[field][n] for n in slots}
    check(all(v['offset_mm']==-.0625 for v in b['placements'].values()),'grasp changed')
    b['joint']['preload_sha256'] = dict.fromkeys(slots)
    b.update(stage=reg['protocol']['id'],split=part,family=row['family'],probes=slots,
             schedule_sha256=a.pin,acquisition_sources=reg['sources'])
    return b


def inventory(reg,part):
    rows = reg['groups'][part]
    result = {f"family_{r['family']:03d}":r for r in rows}
    check(len(result)==len(rows)>0,'duplicated index')
    return result


def history(a):
    prior = audit.prior_clouds(a.training,a.evaluation)
    directory = a.earlier
    index = read(directory/'audit.json')
    check(sha(directory/'audit.json')==read(FAILED)['scoring'] and index['physical_coverage'],
          'earlier coverage missing')
    for name,h in index['files'].items():
        report,points = directory/(name+'.json'),directory/(name+'.npy')
        check(sha(report)==h and sha(points)==read(report)['clouds'],'changed prior')
        prior.append(np.load(points,allow_pickle=False))
    check(len(prior)==396,'missing measurements')
    return prior


def space(root,count):
    check(shutil.disk_usage(root).free>RESERVE+count*17*1024**2,'storage reserve reached')


def acquire(a,reg,part,model):
    root = a.out
    entries = inventory(reg,part)
    check(a.workers==4 and root.resolve().drive.upper()=='F:' and a.stage_dir.resolve().drive.upper()=='F:',
          'storage or workers')
    space(root.parent,sum(len(r['jobs']) for r in entries.values()))
    if part==next(iter(reg['groups'])):
        root.mkdir(exist_ok=False)
        target = root/'dictionary'
        target.mkdir()
        for f,pin in delta.DICTIONARY.items():
            src = a.dictionary/f
            check(sha(src)==pin,'dictionary mismatch')
            shutil.copyfile(src,target/f)
    bg = delta.dictionary(root/'dictionary')
    group = root/part
    group.mkdir(exist_ok=False)
    put(group/'start.json',dict(schedule=a.pin,part=part,model=sha(model) if model else None))
    parent = sha(group/'start.json')
    for n,row in entries.items():
        space(root,64)
        folder = group/n
        folder.mkdir(exist_ok=False)
        params = copy(a)
        params.out = folder/'staging'
        batch = family(a,reg,part,row)
        print('begin',part,n,flush=True)
        pilot.collect(params,batch,worker)
        check(read(params.out/'outcomes.json')==dict.fromkeys(row['jobs'],'completed'),'incomplete retained')
        result = store.archive(folder,bg,row['jobs'])
        put(folder/'acquired.json',dict(result,previous=parent,name=n,schedule=a.pin))
        parent = sha(folder/'acquired.json')
        store.release_staging(folder,result)
        space(root,0)
        print('sealed',part,n,parent,flush=True)
    put(group/'finish.json',dict(chain=parent,start=sha(group/'start.json')))


def chain(a,reg,part,model):
    group = a.out/part
    check(read(group/'start.json')==dict(schedule=a.pin,part=part,model=sha(model) if model else None),
          'changed observer')
    files = {}
    previous_hash = sha(group/'start.json')
    for n,row in inventory(reg,part).items():
        f = group/n/'acquired.json'
        rec = read(f)
        check(rec['previous']==previous_hash and rec['name']==n and rec['schedule']==a.pin
              and set(rec['frames'])=={k+'/'+frame for k in row['jobs'] for frame in delta.SHOTS},
              'broken chain')
        previous_hash = files[n] = sha(f)
    check(read(group/'finish.json')==dict(chain=previous_hash,start=sha(group/'start.json')),'broken finish')
    return files


def predict(a,reg,part,model):
    files = chain(a,reg,part,model)
    group = a.out/part
    out = group/'pred'
    out.mkdir(exist_ok=False)
    bundle = read(model) if model else {}
    bg = delta.dictionary(a.out/'dictionary')
    seen,manifest = set(),{}
    for n in files:
        rec = read(group/n/'acquired.json')
        check(sha(group/n/'camera.zip')==rec['camera'] and not seen.intersection(rec['frames'].values())
              and len(set(rec['frames'].values()))==len(rec['frames']),'camera set mismatch')
        seen.update(rec['frames'].values())
        manifest[n] = rec['frames']
    put(out/'start.json',dict(schedule=a.pin,files=files,model=sha(model) if model else None,manifest=manifest))
    locked = {}
    with sensor.channel(bundle.get('models'),bundle.get('selection')) as camera:
        for n,row in inventory(reg,part).items():
            values = {}
            with ZipFile(group/n/'camera.zip') as source:
                for slot,job in row['jobs'].items():
                    reader = delta.Sequence(bg,job['seed'])
                    lookup = {k[:-4]:manifest[n][slot+'/'+k] for k in delta.SHOTS}
                    def exposure(path,pin):
                        check(pin==lookup[path.stem],'frame binding')
                        return reader.decode(source.read(slot+'/'+path.name),path.name,pin)
                    with patch.multiple(blind,NAMES=[slot],exposure=exposure):
                        values.update(blind.family(camera,group/n,{slot+'/'+k:h for k,h in lookup.items()}))
                    check(reader.index==10,'wrong frame count')
            put(out/(n+'.json'),values)
            locked[n] = sha(out/(n+'.json'))
            print('bound',n,flush=True)
    put(out/'lock.json',dict(start=sha(out/'start.json'),files=locked))
    print('locked',sha(out/'lock.json'))


def verify(a,reg,part,model):
    files = chain(a,reg,part,model)
    group = a.out/part
    out = group/'pred'
    start,lock = read(out/'start.json'),read(out/'lock.json')
    check(start['schedule']==a.pin and start['files']==files and lock['start']==sha(out/'start.json')
          and start['model']==(sha(model) if model else None)
          and list(files)==list(lock['files'])==list(start['manifest']),'unbound predictions')
    for n,row in inventory(reg,part).items():
        p = out/(n+'.json')
        check(sha(p)==lock['files'][n],'changed prediction')
        val = read(p)
        check(list(val)==list(row['jobs']) and all(list(v)==blind.SHOTS for v in val.values())
              and {s+'/'+k+'.npz':t['sha256'] for s,x in val.items() for k,t in x.items()}
              ==start['manifest'][n]==read(group/n/'acquired.json')['frames'],'changed exposure')
    return sha(out/'lock.json')

def measured(tcp,u,v,job):
    check(tcp.shape==(672,2,3,4) and np.isfinite(tcp).all() and
          np.allclose(np.stack([u,v])@np.stack([u,v]).T,np.eye(2),atol=1e-7,rtol=0),'bad axes')
    result = {}
    for i,(arm,sign) in enumerate(audit.audit.score.cut.SIDES.items()):
        normal = job['actual_um'][arm]
        along = job['along_um'][arm]
        check(arm==ARMS[i] and along==shear(normal),'wrong lateral shift')
        motion = (tcp[:,i,:,3]-tcp[1,i,:,3])*1e6
        target = -sign*(normal-50)*u+along*v
        expected = np.outer(np.arange(4)/3.,target)
        error = float(np.linalg.norm(motion[[1,3,5,7]]-expected,axis=1).max())
        drift = float(np.linalg.norm(motion[7:]-motion[7],axis=1).max())
        result[arm] = dict(max_error_um=error,postload_drift_um=drift,passed=error<=2 and drift<=2)
    return result


def inspect(a,reg,part,model,prior):
    seal = verify(a,reg,part,model)
    group = a.out/part
    labels = group/'audit'
    labels.mkdir(exist_ok=False)
    fk = dev.audit.score.reference_model()
    files,distances,items,observations = {},{},[],[]
    lock = read(group/'pred/lock.json')
    for n,row in inventory(reg,part).items():
        d = group/n
        record = read(d/'acquired.json')
        batch = family(a,reg,part,row)
        f = group/'pred'/(n+'.json')
        check(sha(f)==lock['files'][n],'changed prediction')
        pred = read(f)
        with store.restore(d,record) as folder,patch.object(audit,'measured',measured):
            check(read(folder/'registration.json')==batch and
                  read(folder/'outcomes.json')==dict.fromkeys(batch['cases'],'completed'),'protocol drift')
            cases,pairs,points = audit.inspect(folder,batch,pred,fk)
        check(len(pairs)==(4 if len(cases)==8 else 0),'bad pairing')
        distances[n] = [dev.audit.separation(x,[p[j] for p in prior]) for j,x in enumerate(points)]
        prior.append(points)
        item = dict(family=row['family'],schedule=a.pin,prediction_lock=seal,acquired=sha(d/'acquired.json'),
                    episodes=cases,pairs=pairs,loads_ok=all(r['loads_ok'] for r in cases))
        dev.audit.save(labels,n,item,points)
        files[n] = sha(labels/(n+'.json'))
        items.append(item)
        for e in cases:
            j = BANDS.index(e['band_m'])
            seq = [pred[e['name']][k] for k in dev.models.READS]
            check([t['key'] for t in e['reviews']]==dev.models.READS and
                  all(x['late']==(x['ms']>200.) and x['ms']>=0 and x['ms']==v['ms']
                  for x,v in zip(seq,e['reviews'],strict=True)),'changed timing')
            observations.append(dict(family=row['family'],key=n+'/'+e['name'],actual=e['actual'],
                                     band=j,pair=bool(pairs and pairs[j]['matched']),sequence=seq))
        print('audited',n,flush=True)
    check(sha(group/'pred/lock.json')==seal,'lock drift')
    counts = {k:[sum(r['band']==j and r['actual']==k for r in observations) for j in range(4)]
              for k in ('PARTIAL','FULL')}
    paired = [sum(r['band']==j and r['pair'] for r in observations)//2 for j in range(4)]
    total = len(items)
    required = 100 if part=='qualification' else total
    physical = (min(map(min,distances.values()))>=.001 and all(x['loads_ok'] for x in items)
                and counts['PARTIAL']==[total]*4 and counts['FULL']==paired==[required]*4)
    mechanical = (previous.scoring.mechanics(items) if part=='qualification' else dev.receipt.mechanical(items))
    report = dict(schedule=a.pin,part=part,lock=seal,files=files,min_node_separation_mm=distances,
                  counts=counts,pairs=paired,physical_coverage=physical,mechanical=mechanical)
    put(labels/'audit.json',report)
    return observations,report


def pilot_result(a,reg):
    rows,report = inspect(a,reg,'pilot',None,history(a))
    ok = (report['physical_coverage'] and len(rows)==32 and report['mechanical']['wall_correct']==160
          and all(v['optical']['bound'] and not v['late'] for r in rows for v in r['sequence']))
    sizes = [sum((a.out/'pilot'/n/(k+'.zip')).stat().st_size for k in ('camera','mechanical'))
             for n in report['files']]
    ok &= max(sizes)<8*17*1024**2
    group = a.out/'pilot'
    summary = dict(schedule=a.pin,predictions=report['lock'],scoring=sha(group/'audit/audit.json'),
                   mechanical=report['mechanical'],minimum_mm=np.min(list(report['min_node_separation_mm'].values()),
                   axis=0).tolist(),group_bytes=sizes,all_bound=all(v['optical']['bound'] for r in rows
                   for v in r['sequence']),passed=ok,qualification=False,online=False)
    put(group/'summary.json',summary)
    print('pilot',ok,sha(group/'summary.json'))


def parser():
    p = pilot.parser()
    p.add_argument('action',choices=('register','verify','acquire','predict','audit'))
    p.add_argument('--pin')
    for k in ('training','evaluation','earlier','dictionary','build','height'):
        p.add_argument('--'+k,type=Path,required=True)
    return p


def start(a,reg,plan,part,model):
    if a.action=='register':
        history(a)
        delta.dictionary(a.dictionary)
        plan.parent.mkdir(exist_ok=False)
        put(plan,reg)
        print('registered',sha(plan))
        return
    check(sha(plan)==a.pin and read(plan)==reg,'schedule changed')
    if a.action=='verify':
        history(a)
        delta.dictionary(a.dictionary)
        for row in reg['groups'][part]:
            b = family(a,reg,part,row)
            check(b['schedule_sha256']==a.pin and list(b['cases'])==list(b['probes']),'wrong family')
        space(a.out.parent,sum(len(r['jobs']) for r in reg['groups'][part]))
        print('verified',part,a.pin)
    elif a.action=='acquire':
        acquire(a,reg,part,model)
    elif a.action=='predict':
        predict(a,reg,part,model)
    else:
        return True
    return False


if __name__=='__main__':
    args = parser().parse_args()
    design = register(args)
    if start(args,design,PLAN,'pilot',None):
        pilot_result(args,design)
