"""Fresh development after the interrupted fixture. Keep v1 receipts immutable."""
from contextlib import contextmanager,ExitStack
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import run_phase4_open_refresh as fixture
import run_phase4_narrow_development as acquisition
from run_phase4_narrow_development import ROOT,pilot,dev
import phase4_open_check as physical
import phase4_narrow_audit as audit
import phase4_narrow_training as stream
import phase4_narrow_release as release
import phase4_narrow_models as models
import run_phase4_narrow_cohort as cohort
from phase4_narrow_predict import check,sha,read,put
from phase4_narrow_audit import blind

SPEC = ROOT/'config/learn/phase4_narrow_development_v2.json'
PARENT = acquisition.REGISTER
INHERITED = models.SPEC
PROOF = ROOT/'validation/task/phase4_open_refresh_v1'
HOME = ROOT/'validation/task/phase4_narrow_development_v2'
PLAN = HOME/'schedule.json'
FIT = HOME/'fit.json'
BASE = 4160000
INSPECT = audit.inspect


def key(x):
    return sha256(('phase4-open-refresh-development-v2/'+str(x)).encode('ascii')).digest()


def matrix(prior):
    pool = [(x,y) for x in range(167,200,2) for y in range(179,200,2) if x!=y and (x,y) not in prior]
    order = sorted(pool,key=key)[:96]
    check(len(order)==96,'insufficient fresh loads')
    rows = []
    for i,loads in enumerate(order):
        for b,band in enumerate(dev.BANDS):
            edge = key(('side',i,b))[0]%2
            for j in (0,1):
                rows.append(dict(index=len(rows),family=i,split=dev.SPLITS[i%6],band_m=band,
                                 preload_um=list(loads),seed=BASE+len(rows),offset_mm=(.50,.36)[j^edge]))
    return rows


def roster():
    config = read(SPEC)
    check(sha(PARENT)==config['parent_schedule']==read(INHERITED)['schedule']
          and sha(fixture.STOP)==config['stop'] and not read(fixture.STOP)['complete']
          and config['range']==f'{BASE}..{BASE+767}','incorrect parent recording')
    old = read(PARENT)
    seeds,spans,prior,files = dev.inventory()
    prior.update(tuple(row['preload_um']) for row in old['jobs'])
    seeds.update(row['seed'] for row in old['jobs'])
    check((183,191) in prior,'control overlap')
    jobs = matrix(prior)
    distinct = {r['seed'] for r in jobs}
    check(len(jobs)==len(distinct)==768 and not seeds&distinct
          and not any(lo<BASE+768 and hi>BASE for lo,hi in spans),'seed collision')
    check(len({tuple(j['preload_um']) for j in jobs})==96,'duplicated loading family')
    check({k:len(acquisition.cohort(dict(jobs=jobs),k)) for k in models.GROUP}
          ==config['families']==old['families'],'split changed')
    return dict(status='REGISTERED_NARROW_DEVELOPMENT_V2_ONLY',protocol=config,
                inherited=old['protocol'],families=config['families'],sources=files,jobs=jobs,
                old_loads_excluded=len(prior),seed_conflicts=0)


@lru_cache(maxsize=2)
def template(build,height):
    check(sha(PROOF/'refresh.json')==read(SPEC)['preflight'],'preflight drift')
    r = read(PROOF/'refresh.json')
    check(r['passed'] and r['summary']==sha(PROOF/'summary.json') and
          read(PROOF/'summary.json')['lock_sha256']==sha(PROOF/'lock.json') and
          all(sha(PROOF/n)==h for n,h in read(PROOF/'lock.json').items()),'incomplete preflight')
    plan = fixture.registration(build,height)
    check(plan['acquisition_sources']==read(PROOF/'summary.json')['sources'],'changed fixture')
    src = [SPEC,PARENT,INHERITED,PROOF/'refresh.json',PROOF/'summary.json',Path(__file__)]
    src.extend(Path(m.__file__) for m in (physical,acquisition,stream,dev))
    plan['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in src})
    plan['acquisition_sources'].update(models.sources())
    return plan


def register(build,height):
    reg = roster()
    plan = template(build,height)
    for name in ('acquisition_sources','mechanical_sources','build','height'):
        reg[name] = plan[name]
    HOME.mkdir(parents=True,exist_ok=False)
    put(PLAN,reg)
    put(FIT,dict(read(INHERITED),id='phase4_narrow_fit_v2',schedule=sha(PLAN)))
    print('registered',len(reg['jobs']),sha(PLAN),sha(FIT))


def checked(build,height):
    reg = read(PLAN)
    check(read(FIT)==dict(read(INHERITED),id='phase4_narrow_fit_v2',schedule=sha(PLAN)),
          'model registration changed')
    draft = roster()
    check(all(reg[k]==v for k,v in draft.items() if k not in ('sources','old_loads_excluded')),
          'changed mechanical inventory')
    plan = template(build,height)
    for name in ('acquisition_sources','mechanical_sources','build','height'):
        if name=='acquisition_sources':
            # The runner binds the revision at runtime. The sealed template
            # already pins the revision and its inherited fit specification.
            current = {k:v for k,v in plan[name].items() if k!=FIT.relative_to(ROOT).as_posix()}
            current[INHERITED.relative_to(ROOT).as_posix()] = sha(INHERITED)
            check(current==reg[name],'changed acquisition source map')
        else:
            check(reg[name]==plan[name],'kernel or mechanical drift')
    for section in ('sources','mechanical_sources','acquisition_sources'):
        check(all(sha(ROOT/k)==pin for k,pin in reg[section].items()),'source drift '+section)
    return reg


def family_plan(build,height,reg,i):
    rows = [j for j in reg['jobs'] if j['family']==i]
    check(len(rows)==8 and len({r['split'] for r in rows})==1,'wrong family')
    batch = deepcopy(template(build,height))
    batch['acquisition_sources'] = reg['acquisition_sources'].copy()
    batch['acquisition_sources'][FIT.relative_to(ROOT).as_posix()] = sha(FIT)
    for name,job in batch['probes'].items():
        b,j = map(int,name.split('_')[1:])
        band = batch['acquisition']['bands_m'][b]
        matches = [r for r in rows if r['band_m']==band]
        check(job['band']==band and len(matches)==2,'wrong band')
        row = matches[j]
        job.update(seed=row['seed'],offset_mm=row['offset_mm'],index=row['index'],
                   actual_um=dict(zip(fixture.ARMS,row['preload_um'],strict=True)))
    batch.update(stage=reg['protocol']['id'],family=i,split=rows[0]['split'],schedule_sha256=sha(PLAN))
    return batch


def inspect(raw,pred,build,height,split,i,previous,reg,seal):
    item,points = INSPECT(raw,pred,build,height,split,i,previous,reg,seal)
    model = audit.score.reference_model()
    for r in item['episodes']:
        d = raw/split/f'family_{i:03d}'/r['name']
        r['opening'] = physical.check_stroke(d,r['result_sha256'],model)
    return item,points


@contextmanager
def revision(pin):
    """Bind the shared immutable prediction, timing and scoring code to v2."""
    check(pin==sha(PLAN)==read(FIT)['schedule'],'wrong launch pin')
    with ExitStack() as stack:
        def bind(module,**fields):
            for name,value in fields.items():
                stack.enter_context(patch.object(module,name,value))
        bind(acquisition,REGISTER=PLAN,live=fixture,checked=checked,family_plan=family_plan)
        bind(blind,PLAN=PLAN,PIN=pin,SOURCES=[*blind.SOURCES,Path(__file__)])
        bind(audit,PLAN=PLAN,PIN=pin,inspect=inspect)
        bind(stream,PIN=pin)
        bind(models,PIN=pin,SPEC=FIT)
        bind(release,PIN=pin)
        bind(cohort,PIN=pin)
        yield


def run(a):
    if a.action=='register':
        return register(a.build,a.height)
    with revision(a.pin):
        reg = checked(a.build,a.height)
        ids = acquisition.cohort(reg,a.split)
        root = a.out
        files = root/'analysis'
        files.mkdir(parents=True,exist_ok=True)
        prior = [files/(s+'-audit') for s in models.GROUP[:models.GROUP.index(a.split)]]
        pred,labels = files/(a.split+'-pred'),files/(a.split+'-audit')
        model = None if not prior else files/(models.GROUP[len(prior)-1]+'.json')
        if a.action=='verify':
            b = family_plan(a.build,a.height,reg,ids[0])
            print('verified',sha(PLAN),a.split,len(ids),b['probes']['probe_0_0'])
        elif a.action=='acquire':
            check(a.workers==4,'four local lanes required')
            if a.split=='train':
                check(not (root/'train').exists(),'training already started')
                print(acquisition.acquire(a,reg,a.split,ids))
            else:
                a.model,a.prior = model,prior
                cohort.collect(a)
        elif a.action=='stream':
            check(a.split=='train','training only')
            stream.stream(root,pred,labels,a.build,a.height,a.wait_seconds)
        elif a.action=='predict':
            check(a.split!='train','training uses the family stream')
            release.bind(root,a.split,model)
            print(blind.lock_group(root,pred,a.split,model))
        elif a.action=='audit':
            check(a.split!='train','training uses the family stream')
            audit.audit_split(root,pred,labels,a.build,a.height,a.split,prior,model)
        elif a.action=='measure':
            models.run(a.split,pred,labels,files/(a.split+'.json'),model)


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('action',choices=('register','verify','acquire','stream','predict','audit','measure'))
    parser.add_argument('--split',choices=models.GROUP,default='train')
    parser.add_argument('--pin')
    parser.add_argument('--wait-seconds',type=int,default=900)
    for option in ('build','height'):
        parser.add_argument('--'+option,type=Path,required=True)
    run(parser.parse_args())
