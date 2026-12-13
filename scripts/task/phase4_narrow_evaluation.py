"""One evaluation revision with unchanged fitted and calibrated v3 optics."""
from contextlib import contextmanager,ExitStack
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import run_phase4_reserve_probe as live
from run_phase4_reserve_probe import ROOT,old,read,sha,check,pilot,codec
from phase4_narrow_v3 import put,acquisition,models,blind,audit,dev
import phase4_reserve_check as check_motion
import phase4_narrow_receipt as receipt

SPEC = ROOT/'config/learn/phase4_narrow_evaluation_v4.json'
PROOF = ROOT/'validation/task/phase4_reserve_probe_v1'
HOME = ROOT/'validation/task/phase4_narrow_evaluation_v4'
PLAN = HOME/'schedule.json'
MODEL = old.HOME/'calibration.json'
EXTRA = (Path(__file__),Path(codec.__file__))
BASE = 4180000
GROUP = 'evaluation'


def key(obj):
    return sha256(('timed-reserved-evaluation-v4/'+str(obj)).encode('ascii')).digest()


def history():
    occupied,spans,prior,files = dev.inventory()
    measured = set()
    for p in (old.second.PARENT,old.second.PLAN,old.PLAN):
        record = read(p)
        stopped = read(p.parent/'stop.json')
        for row in record['jobs']:
            point = tuple(row['preload_um'])
            prior.add(point)
            occupied.add(row['seed'])
            if row['split'] in ('train','calibration') and (p==old.PLAN or row['family']<=stopped['interrupted']):
                measured.add(point)
    return occupied,spans,prior,measured,files


def roster():
    spec = read(SPEC)
    occupied,spans,prior,measured,files = history()
    pool = [(a,b) for a in range(166,199,2) for b in range(179,200,2) if (a,b) not in prior
            and all(max(abs(x-a),abs(y-b))>=2 for x,y in measured)]
    jobs = []
    for i,point in enumerate(sorted(pool,key=key)[:32],100):
        for b,band in enumerate(dev.BANDS):
            bit = key(('order',i,b))[0]%2
            for j in (0,1):
                jobs.append(dict(index=len(jobs),family=i,split=GROUP,preload_um=list(point),band_m=band,
                                 offset_mm=(.50,.36)[j^bit],seed=BASE+len(jobs)))
    check(len(jobs)==spec['episodes']==256 and spec['range']==f'{BASE}..{BASE+255}'
          and not {j['seed'] for j in jobs}&occupied and all(b<=BASE or a>=BASE+256 for a,b in spans)
          and len({tuple(j['preload_um']) for j in jobs})==spec['families']==32,'incomplete new inventory')
    return dict(protocol=spec,jobs=jobs,sources=files)


def proof():
    spec = read(SPEC)
    result = read(PROOF/'summary.json')
    lock = read(PROOF/'lock.json')
    check(sha(old.PLAN)==spec['predecessor'] and sha(live.STOP)==spec['stopped']
          and not read(live.STOP)['scoring'] and not read(live.STOP)['complete']
          and sha(old.HOME/'train.json')==spec['training'] and sha(MODEL)==spec['calibration']
          and read(MODEL)['parent']==spec['training'] and read(MODEL)['ready']
          and read(MODEL)['models']==read(old.HOME/'train.json')['models'],'predecessor drift')
    check(sha(PROOF/'summary.json')==spec['preflight'] and result['passed']
          and result['plan']==sha(PROOF/'plan.json') and result['lock']==sha(PROOF/'lock.json')
          and lock['start']==sha(PROOF/'start.json') and len(lock['files'])==4
          and all(sha(PROOF/(k+'.json'))==h for k,h in lock['files'].items()),'fixture evidence drift')
    return read(PROOF/'plan.json')


@lru_cache(maxsize=2)
def template(build,height):
    plan = proof()
    batch = live.family(build,height,0)
    check(batch['acquisition_sources']==plan['source'] and batch['mechanical_sources']==plan['mechanical']
          and [batch[k]['dll_sha256'] for k in ('build','height')]==plan['kernels'],'changed fixture')
    paths = [SPEC,MODEL,old.HOME/'train.json',old.FIT,old.HOME/'train-receipt.json',
             old.HOME/'calibration-receipt.json',PROOF/'summary.json',PROOF/'lock.json',PROOF/'plan.json',
             Path(receipt.__file__),Path(check_motion.__file__),Path(dev.__file__),Path(acquisition.__file__),*EXTRA]
    batch['acquisition_sources'].update(read(MODEL)['sources'])
    batch['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return batch


def schedule(build,height):
    result = roster()
    batch = template(build,height)
    for k in ('acquisition_sources','mechanical_sources','build','height'):
        result[k] = batch[k]
    for k in ('acquisition_sources','mechanical_sources'):
        check(all(sha(ROOT/f)==h for f,h in result[k].items()),'source drift '+k)
    return result


def family_plan(build,height,reg,i):
    batch = deepcopy(template(build,height))
    rows = [r for r in reg['jobs'] if r['family']==i]
    check(len(rows)==8 and {r['split'] for r in rows}=={GROUP},'not a registered family')
    for name,job in batch['probes'].items():
        r = [x for x in rows if x['band_m']==job['band']][int(name[-1])]
        job.update(index=r['index'],seed=r['seed'],offset_mm=r['offset_mm'],
                   actual_um=dict(zip(live.ARMS,r['preload_um'],strict=True)))
        check(batch['placements'][name]['offset_mm']==-.0625,'grip shift')
    batch.update(stage=reg['protocol']['id'],family=i,split=GROUP,schedule_sha256=sha(PLAN))
    return batch


@contextmanager
def bound(pin):
    check(sha(PLAN)==pin,'wrong launch pin')
    with ExitStack() as stack:
        for module,attrs in [
            (acquisition,dict(REGISTER=PLAN,live=live,family_plan=family_plan)),
            (blind,dict(PLAN=PLAN,PIN=pin,SOURCES=[*blind.SOURCES,*EXTRA],exposure=codec.exposure,
                        sensor_manifest=old.sensor_manifest)),
            (audit,dict(PLAN=PLAN,PIN=pin)),(models,dict(PIN=pin))]:
            for k,v in attrs.items():
                stack.enter_context(patch.object(module,k,v))
        yield


def predecessors(directory):
    dirs = [directory/(s+'-audit') for s in ('train','calibration')]
    with old.revision(sha(old.PLAN)):
        old.cohort.verify(GROUP,MODEL,dirs)
    return dirs


def predict_start(root,ids,pin):
    check(read(root/'start.json')==dict(schedule=pin,model=sha(MODEL),families=ids,
          predecessors=read(MODEL)['audits'],source=sha(Path(__file__))),'changed model assignment')
    previous = pin
    for i in ids:
        f = root/GROUP/f'family_{i:03d}'/'acquired.json'
        r = read(f)
        check(r['family']==i and r['previous']==previous and r['schedule']==pin and r['complete']
              and r['split']==GROUP,'incomplete release')
        previous = sha(f)
    check(read(root/'finish.json')==dict(start=sha(root/'start.json'),chain=previous),'broken acquisition')
    return previous


def verify_episode(folder,row,fk):
    t = check_motion.motion(folder,row['result_sha256'],fk)
    row['stroke'] = t
    row['opening'] = dict(original_drift_um=t['original_um'],adjust_um=max(t['adjustment_um']),
                          step_mm=t['travel_mm'],residual_um=t['residual_um'],
                          measured_tip_um=t['tip_error_um'],pre_um=t['max_gap_um'])


def audit_all(a,reg,prior,pred,labels):
    blind.verified(pred,GROUP,MODEL)
    seal = sha(pred/'lock.json')
    labels.mkdir(exist_ok=False)
    earlier,clouds = {},[]
    for folder in prior:
        report = read(folder/'audit.json')
        earlier[report['split']] = sha(folder/'audit.json')
        for name in report['files']:
            clouds.append(np.load(folder/(name+'.npy'),allow_pickle=False))
    check(earlier==read(MODEL)['audits'] and len(clouds)==64,'missing historical measurements')
    previous = a.pin
    fk = audit.score.reference_model()
    files,distances,items = {},{},[]
    for i in acquisition.cohort(reg,GROUP):
        name = f'family_{i:03d}'
        row,points = audit.inspect(a.out,pred,a.build,a.height,GROUP,i,previous,reg,seal)
        for ep in row['episodes']:
            verify_episode(a.out/GROUP/name/ep['name'],ep,fk)
        previous = row['acquired']
        distances[name] = [audit.separation(x,[v[j] for v in clouds]) for j,x in enumerate(points)]
        clouds.append(points)
        audit.save(labels,name,row,points)
        files[name] = sha(labels/(name+'.json'))
        items.append(row)
        print('audited',i,flush=True)
    counts = {state:[sum(e['actual']==state for row in items for e in row['episodes'][j*2:j*2+2])
                     for j in range(4)] for state in ('PARTIAL','FULL')}
    counts['matched'] = [sum(row['pairs'][j]['matched'] for row in items) for j in range(4)]
    ok = (all(r['loads_ok'] for r in items) and all(min(v)>=.001 for v in distances.values())
          and counts['PARTIAL']==counts['FULL']==[32]*4 and min(counts['matched'])>=2)
    put(labels/'audit.json',dict(split=GROUP,schedule=a.pin,sources=audit.pins(),prior=earlier,lock=seal,
       files=files,min_node_separation_mm=distances,counts=counts,physical_coverage=ok))
    print('physical coverage',ok,counts)


def summarize(a,reg,pred,labels,tip):
    rows,report = models.load_data(pred,labels,GROUP,MODEL)
    check(report['prior']==read(MODEL)['audits'],'unbound calibration')
    items,previous = [],a.pin
    for name in report['files']:
        item = read(labels/(name+'.json'))
        batch = family_plan(a.build,a.height,reg,item['family'])
        previous = receipt.verify_family(a.out,GROUP,name,item,previous,batch)
        items.append(item)
    check(previous==tip,'changed chain')
    choice = read(MODEL)['selection']
    result = models.validate(rows,choice,32,26,replay=True)
    result['optical_criteria'] = result['passed']
    result['passed'] &= report['physical_coverage']
    result.update(schedule=a.pin,model=sha(MODEL),selection=choice,previous=report['prior'],
                  acquisition=tip,predictions=report['lock'],scoring=sha(labels/'audit.json'),
                  physical_coverage=report['physical_coverage'],counts=report['counts'],
                  bands_m=reg['guide_order'],mechanical=receipt.mechanical(items),
                  min_separation_mm=np.min(list(report['min_node_separation_mm'].values()),axis=0).tolist(),
                  qualification=False,online=False,source=sha(Path(__file__)))
    output = a.out/'analysis/summary.json'
    put(output,result)
    print('development evaluation',result['passed'],sha(output))


def run(a):
    reg = schedule(a.build,a.height)
    reg['guide_order'] = template(a.build,a.height)['acquisition']['bands_m']
    ids = acquisition.cohort(reg,GROUP)
    earlier = predecessors(a.evidence)
    if a.action=='register':
        HOME.mkdir(parents=True,exist_ok=False)
        put(PLAN,reg)
        print('registered',len(ids),sha(PLAN))
        return
    saved = read(PLAN)
    check({k:v for k,v in saved.items() if k!='sources'}=={k:v for k,v in reg.items() if k!='sources'}
          and all(sha(ROOT/k)==h for k,h in saved['sources'].items()),'inventory drift')
    root = a.out
    pred,labels = root/'analysis/pred',root/'analysis/audit'
    with bound(a.pin):
        if a.action=='verify':
            check(blind.cohorts()[GROUP]==ids and family_plan(a.build,a.height,reg,ids[0])['schedule_sha256']
                  ==blind.PIN==models.PIN==audit.PIN==a.pin,'wrong plan binding')
            print('verified',len(ids),a.pin)
        elif a.action=='acquire':
            check(not root.exists() and a.workers==4 and shutil.disk_usage(root.parent).free>40e9,
                  'invalid or occupied destination')
            root.mkdir()
            put(root/'start.json',dict(schedule=a.pin,model=sha(MODEL),families=ids,
                predecessors=read(MODEL)['audits'],source=sha(Path(__file__))))
            last = acquisition.acquire(a,reg,GROUP,ids)
            put(root/'finish.json',dict(start=sha(root/'start.json'),chain=last))
        else:
            tip = predict_start(root,ids,a.pin)
            if a.action=='predict':
                print(blind.lock_group(root,pred,GROUP,MODEL))
            elif a.action=='audit':
                audit_all(a,reg,earlier,pred,labels)
            else:
                summarize(a,reg,pred,labels,tip)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('action',choices=('register','verify','acquire','predict','audit','measure'))
    p.add_argument('--pin')
    for k in ('evidence','build','height'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
