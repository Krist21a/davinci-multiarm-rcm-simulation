"""Independent narrow development using the qualified timing preflight only."""
from contextlib import ExitStack,contextmanager
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import run_phase4_stroke_clock as fixture
from run_phase4_stroke_clock import ROOT,second,codec,check,read,put,sha,pilot,blind
from phase4_narrow_v2 import acquisition,models,audit,dev,cohort,release,stream
import phase4_stroke_check as physical

SPEC = ROOT/'config/learn/phase4_narrow_development_v3.json'
HOME = ROOT/'validation/task/phase4_narrow_development_v3'
PROOF = ROOT/'validation/task/phase4_stroke_clock_v1'
DRY = ROOT/'validation/task/phase4_narrow_v3_prelaunch/schedule.json'
PLAN = HOME/'schedule.json'
FIT = HOME/'fit.json'
BASE = 4170000
EXTRA = (Path(__file__),Path(codec.__file__),Path(physical.__file__))
MANIFEST = blind.sensor_manifest
PLANNER = second.family_plan


def key(x):
    return sha256(('phase4-timed-development-v3/'+str(x)).encode('ascii')).digest()


def roster():
    config = read(SPEC)
    old = read(second.PLAN)
    check(sha(second.PLAN)==config['parent_schedule'] and sha(fixture.STOP)==config['stop']
          and not read(fixture.STOP)['complete'] and not read(fixture.STOP)['fit']
          and sha(second.INHERITED)==old['acquisition_sources'][second.INHERITED.relative_to(ROOT).as_posix()]
          and config['range']==f'{BASE}..{BASE+767}','changed predecessor')
    seeds,spans,prior,files = dev.inventory()
    for plan in (old,read(second.PARENT)):
        prior.update(tuple(r['preload_um']) for r in plan['jobs'])
        seeds.update(r['seed'] for r in plan['jobs'])
    check(all(tuple(x) in prior for x in read(fixture.SPEC)['preload_um']),'missing preflight load')
    pool = [(x,y) for x in range(166,199,2) for y in range(179,200,2) if (x,y) not in prior]
    jobs = []
    for i,loads in enumerate(sorted(pool,key=key)[:96]):
        for b,band in enumerate(dev.BANDS):
            edge = key(('edge',i,b))[0]%2
            for j in (0,1):
                jobs.append(dict(index=len(jobs),family=i,split=dev.SPLITS[i%6],band_m=band,
                                 preload_um=list(loads),seed=BASE+len(jobs),offset_mm=(.50,.36)[edge^j]))
    check(len(jobs)==768 and not seeds&{r['seed'] for r in jobs}
          and all(lo>=BASE+768 or hi<=BASE for lo,hi in spans),'insufficient data or seed overlap')
    check({k:len(acquisition.cohort(dict(jobs=jobs),k)) for k in models.GROUP}
          ==config['families']==old['families'],'cohort changed')
    check(sha(DRY)=='d6dfdf32dbc348850ad94951c258d6a5e4ac9bc02e7bba2bea2c25263d08d193' and jobs==read(DRY)['jobs'],
          'dry-run inventory changed')
    return dict(status='REGISTERED_TIMED_NARROW_DEVELOPMENT_ONLY',protocol=config,preview=sha(DRY),
                inherited=old['inherited'],families=config['families'],sources=files,jobs=jobs,
                old_loads_excluded=len(prior),seed_conflicts=0)


@lru_cache(maxsize=2)
def template(build,height):
    result = read(PROOF/'summary.json')
    plan = read(PROOF/'plan.json')
    lock = read(PROOF/'lock.json')
    check(sha(PROOF/'summary.json')==read(SPEC)['preflight'] and result['passed']
          and result['plan']==sha(PROOF/'plan.json') and result['lock']==sha(PROOF/'lock.json')
          and lock['start']==sha(PROOF/'start.json') and len(lock['files'])==4
          and all(sha(PROOF/(k+'.json'))==v for k,v in lock['files'].items()),'unsealed timing preflight')
    batch = deepcopy(fixture.header(build,height))
    for part,field in (('source','acquisition_sources'),('mechanical','mechanical_sources')):
        check(all(batch[field][k]==h==sha(ROOT/k) for k,h in plan[part].items()),'changed fixture')
    check([batch[k]['dll_sha256'] for k in ('build','height')]==plan['kernels'],'kernel mismatch')
    src = [SPEC,DRY,second.PLAN,second.PARENT,second.INHERITED,PROOF/'summary.json',PROOF/'plan.json',
           PROOF/'lock.json',*EXTRA,Path(dev.__file__),Path(stream.__file__)]
    pins = models.sources()
    pins.pop(FIT.relative_to(ROOT).as_posix(),None)
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in src})
    batch['acquisition_sources'].update(pins)
    return batch


def register(build,height):
    reg = roster()
    plan = template(build,height)
    for k in ('acquisition_sources','mechanical_sources','build','height'):
        reg[k] = plan[k]
    HOME.mkdir(parents=True,exist_ok=False)
    put(PLAN,reg)
    put(FIT,dict(read(second.INHERITED),id='phase4_narrow_fit_v3',schedule=sha(PLAN)))
    print('registered',len(reg['jobs']),sha(PLAN),sha(FIT))


def checked(build,height):
    reg = read(PLAN)
    check(read(FIT)==dict(read(second.INHERITED),id='phase4_narrow_fit_v3',schedule=sha(PLAN)),
          'changed fit procedure')
    start = roster()
    check(all(reg[k]==v for k,v in start.items() if k not in ('sources','old_loads_excluded')),
          'changed timed fixture inventory')
    plan = template(build,height)
    for k in ('acquisition_sources','mechanical_sources','build','height'):
        check(plan[k]==reg[k],'changed kernel or source map '+k)
    for k in ('sources','acquisition_sources','mechanical_sources'):
        check(all(sha(ROOT/path)==h for path,h in reg[k].items()),'source drift '+k)
    return reg


def family_plan(build,height,reg,i):
    # The v2 planner already checks acquisition/inventory band-order conversion.
    with patch.object(second,'PLAN',PLAN),patch.object(second,'FIT',FIT),patch.object(second,'template',template):
        batch = PLANNER(build,height,reg,i)
    check(all(p['offset_mm']==-.0625 for p in batch['placements'].values()),'changed original grip')
    return batch


def inspect(raw,pred,build,height,split,i,previous,reg,seal):
    item,points = second.INSPECT(raw,pred,build,height,split,i,previous,reg,seal)
    fk = audit.score.reference_model()
    for ep in item['episodes']:
        folder = raw/split/f'family_{i:03d}'/ep['name']
        t = physical.inspect_motion(folder,ep['result_sha256'],fk)
        ep['stroke'] = t
        ep['opening'] = dict(original_drift_um=t['original_um'],adjust_um=max(t['adjustment_um']),
                             step_mm=t['travel_mm'],residual_um=t['residual_um'],
                             measured_tip_um=t['tip_error_um'],pre_um=t['max_gap_um'])
    return item,points


def sensor_manifest(folder):
    check(read(folder/'acquired.json')['complete'],'incomplete input, no predictions')
    return MANIFEST(folder)


@contextmanager
def revision(pin):
    check(pin==sha(PLAN)==read(FIT)['schedule'],'wrong launch pin')
    with ExitStack() as stack:
        def bind(module,**fields):
            for name,value in fields.items():
                stack.enter_context(patch.object(module,name,value))
        bind(acquisition,REGISTER=PLAN,live=fixture,checked=checked,family_plan=family_plan)
        bind(blind,PLAN=PLAN,PIN=pin,SOURCES=[*blind.SOURCES,*EXTRA],exposure=codec.exposure,
             sensor_manifest=sensor_manifest)
        bind(audit,PLAN=PLAN,PIN=pin,inspect=inspect)
        bind(stream,PIN=pin)
        bind(models,PIN=pin,SPEC=FIT)
        bind(release,PIN=pin)
        bind(cohort,PIN=pin)
        yield


def run(a):
    if a.action=='register':
        return register(a.build,a.height)
    if a.action=='verify':
        with revision(a.pin):
            reg = checked(a.build,a.height)
            ids = acquisition.cohort(reg,a.split)
            batch = family_plan(a.build,a.height,reg,ids[0])
            check(acquisition.REGISTER==audit.PLAN==blind.PLAN==PLAN and models.SPEC==FIT
                  and batch['schedule_sha256']==sha(PLAN)==a.pin==models.PIN==blind.PIN
                  ==audit.PIN==release.PIN==cohort.PIN==stream.PIN,'inconsistent launch bindings')
            print('verified',sha(PLAN),a.split,len(ids),batch['probes']['probe_0_0'])
        return
    if a.action=='receipt':
        import phase4_narrow_receipt as evidence
        with revision(a.pin),patch.object(evidence,'live',sys.modules[__name__]):
            doc = evidence.report(a.out,a.split,a.pin,a.build,a.height)
            output = a.out/'analysis'/(a.split+'-receipt.json')
            put(output,doc)
            print(a.split,doc['ready'],sha(output))
        return
    with patch.object(second,'revision',revision),patch.object(second,'checked',checked),\
         patch.object(second,'family_plan',family_plan):
        second.run(a)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('action',choices=('register','verify','acquire','stream','predict','audit','measure','receipt'))
    p.add_argument('--split',choices=models.GROUP,default='train')
    p.add_argument('--pin')
    p.add_argument('--wait-seconds',type=int,default=900)
    for keyname in ('build','height'):
        p.add_argument('--'+keyname,type=Path,required=True)
    run(p.parse_args())
