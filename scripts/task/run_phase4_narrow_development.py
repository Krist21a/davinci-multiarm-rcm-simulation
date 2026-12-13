"""Write-once development inventory and bounded acquisition of training families."""
from copy import copy
import json
from pathlib import Path
import shutil
import sys

import run_phase4_load_screen as live
from run_phase4_load_screen import base,check,pilot,ROOT

sys.path.insert(0,str(ROOT/'scripts/learn'))
import phase4_families as dev

SPEC = ROOT/'config/learn/phase4_narrow_development_v1.json'
PROOF = ROOT/'validation/task/phase4_load_screen_v1'
REGISTER = ROOT/'validation/task/phase4_narrow_development_v1/schedule.json'


def put(path,document):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(document,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')


def sources(build,height):
    gate = base.load(SPEC)
    proof = base.load(PROOF/'summary.json')
    plan = live.registration(build,height)
    check(base.sha256(PROOF/'summary.json')==gate['prior'] and proof['passed']
          and proof['sources']==plan['acquisition_sources']
          and proof['lock_sha256']==base.sha256(PROOF/'lock.json')
          and all(base.sha256(PROOF/n)==h for n,h in base.load(PROOF/'lock.json').items()),
          'missing measured preflight')
    files = [Path(__file__),SPEC,PROOF/'summary.json',Path(dev.__file__),
             ROOT/'scripts/vision/phase4_span.py',ROOT/'scripts/vision/phase4_plain_read.py',
             ROOT/'scripts/analysis/phase4_load_check.py',ROOT/'scripts/task/run_bilateral_initial_v1.py']
    plan['acquisition_sources'].update({p.relative_to(ROOT).as_posix():base.sha256(p) for p in files})
    return plan


def register(build,height):
    plan = sources(build,height)
    draft = dev.draft()
    gate = base.load(SPEC)
    check(gate['families']==draft['families'] and draft['overlaps']==0
          and gate['range']==f"{dev.BASE}..{dev.BASE+767}",'invalid inventory')
    draft.update(status='REGISTERED_NARROW_DEVELOPMENT_ONLY',protocol=gate,
                 acquisition_sources=plan['acquisition_sources'],mechanical_sources=plan['mechanical_sources'],
                 projection=plan['build'],height=plan['height'])
    REGISTER.parent.mkdir(parents=True,exist_ok=True)
    put(REGISTER,draft)
    print('registered',len(draft['jobs']),base.sha256(REGISTER))


def checked(build,height):
    plan = sources(build,height)
    reg = base.load(REGISTER)
    check(reg['status']=='REGISTERED_NARROW_DEVELOPMENT_ONLY' and reg['protocol']==base.load(SPEC)
          and reg['projection']==plan['build'] and reg['height']==plan['height'] and
          all(reg[k]==plan[k] for k in ('acquisition_sources','mechanical_sources')),'source drift')
    for part in ('sources','mechanical_sources','acquisition_sources'):
        check(all(base.sha256(ROOT/k)==pin for k,pin in reg[part].items()),'registry drift '+part)
    seeds,spans,previous,_ = dev.inventory()
    check(dev.validate(reg['jobs'],seeds,spans,previous)==reg['families'],'mechanical roster changed')
    return reg


def family_plan(build,height,reg,i):
    check(type(i) is int and 0<=i<96,'bad family')
    rows = [j for j in reg['jobs'] if j['family']==i]
    batch = sources(build,height)
    check(len(rows)==8 and len({r['split'] for r in rows})==1,'mixed cohort')
    for name,job in batch['probes'].items():
        # The P1 launcher's band order differs from the inventory.
        band,side = map(int,name.split('_')[1:])
        target = batch['acquisition']['bands_m'][band]
        same = [j for j in rows if j['band_m']==target]
        check(len(same)==2 and job['band']==target,'wrong guide')
        row = same[side]
        job.update(seed=row['seed'],offset_mm=row['offset_mm'],index=row['index'],
                   actual_um=dict(zip(live.ARMS,row['preload_um'],strict=True)))
    batch.update(stage=reg['protocol']['id'],family=i,split=rows[0]['split'],
                 schedule_sha256=base.sha256(REGISTER),loading_template=batch.pop('loads'))
    return batch


def cohort(reg,split):
    return sorted({j['family'] for j in reg['jobs'] if j['split']==split})


def acquire(args,reg,split,order):
    """No resume within a family. Only a contiguous prefix may be extended."""
    check(order and order==cohort(reg,split)[:len(order)],'non-prefix selection')
    schedule = base.sha256(REGISTER)
    group = args.out/split
    group.mkdir(parents=True,exist_ok=True)
    parent = schedule
    for i in order:
        a = copy(args)
        a.out = group/f'family_{i:03d}'
        proof = a.out/'acquired.json'
        if proof.exists():
            receipt = base.load(proof)
            check(receipt['previous']==parent and receipt['family']==i and receipt['complete']
                  and receipt['schedule']==schedule and receipt['split']==split and
                  all(base.sha256(a.out/f)==pin for f,pin in receipt['files'].items()),'broken family chain')
        else:
            check(not a.out.exists() and base.sha256(REGISTER)==schedule,'interrupted family, no retry')
            check(shutil.disk_usage(group).free>8_000_000_000,'insufficient disk reserve')
            plan = family_plan(args.build,args.height,reg,i)
            check(plan['split']==split,'cohort mismatch')
            print('begin',split,i,flush=True)
            pilot.collect(a,plan,live.worker)
            expected = set(plan['probes'])
            outcomes = base.load(a.out/'outcomes.json')
            complete = (set(outcomes)==expected and all(v=='completed' for v in outcomes.values()))
            paths = ['registration.json','outcomes.json']
            for slot in plan['probes']:
                paths += [slot+'/'+k for k in ('run.json','result.json','protocol.json')]
            put(proof,dict(family=i,split=split,schedule=schedule,previous=parent,complete=complete,
                           files={f:base.sha256(a.out/f) for f in paths}))
            check(complete,'incomplete family retained')
            print('sealed',split,i,base.sha256(proof),flush=True)
        parent = base.sha256(proof)
    return parent


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('action',choices=('register','training'))
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--height',type=Path,required=True)
    p.add_argument('--through',type=int,choices=range(1,49),default=48)
    a = p.parse_args()
    if a.action=='register':
        register(a.build,a.height)
    else:
        reg = checked(a.build,a.height)
        train = cohort(reg,'train')
        print(acquire(a,reg,'train',train[:a.through]))
