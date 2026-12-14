"""New-family development of the centre transect. No optical command path."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_medial_pilot as pilot
from phase4_medial_pilot import ROOT,read,sha,check,put,dev,BANDS

ID = 'phase4_medial_development_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
PLAN = HOME/'schedule.json'
PARTS = ['train','calibration','evaluation']


def rank(spec,domain,x):
    return sha256(f"{spec['salt']}/{domain}/{x}".encode('ascii')).digest()


def draw(spec,exclude,n):
    candidates = [(x,y) for x in range(166,200) for y in range(178,200)
                  if x!=y and (x,y) not in exclude]
    check(len(candidates)>=n,'no fresh vectors')
    return sorted(candidates,key=lambda x:rank(spec,'draw',x))[:n]


def offsets(spec,point,paired=True):
    if not paired:
        return [[.50] for _ in BANDS]
    return [[.50,.36][::1-2*(rank(spec,'side',(point,j))[0]%2)] for j in range(4)]


def pilot_points():
    return set(map(tuple,read(pilot.SPEC)['corners_um']))


def design(spec):
    check(spec['id']==ID and spec['range']=='4201000..4201767' and
          spec['families']==dict(train=48,calibration=16,evaluation=32),'bad split')
    points = draw(spec,pilot_points(),96)
    rows = [pilot.jobs(i,p,offsets(spec,p),4201000+8*i) for i,p in enumerate(points)]
    check(pilot.validate(rows,4201000,768)==set(points),'development roster')
    return {k:rows[a:b] for k,a,b in zip(PARTS,(0,48,64),(48,64,96),strict=True)}


def registration(a):
    spec = read(SPEC)
    result = read(pilot.HOME/'summary.json')
    check(sha(pilot.PLAN)==spec['pilot_schedule'] and sha(pilot.HOME/'summary.json')==spec['pilot']
          and result['passed'] and not result['qualification'] and result['schedule']==sha(pilot.PLAN)
          and result['predictions']==sha(pilot.HOME/'lock.json') and result['scoring']==sha(pilot.HOME/'audit.json')
          and pilot.register(a)==read(pilot.PLAN),'pilot drift')
    reg = pilot.sources(a.build,a.height)
    paths = [SPEC,Path(__file__),pilot.PLAN,pilot.HOME/'summary.json',pilot.HOME/'audit.json',
             pilot.HOME/'lock.json',Path(dev.models.__file__),Path(dev.receipt.__file__)]
    reg['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(reg,protocol=spec,groups=design(spec))


def append_history(prior,directory,result,count):
    summary = read(result)
    check(sha(directory/'summary.json')==sha(result) and
          sha(directory/'pred/lock.json')==summary['predictions'] and
          sha(directory/'audit/audit.json')==summary['scoring'],'receipt drift')
    audit = read(directory/'audit/audit.json')
    check(audit['physical_coverage'] and len(audit['files'])==count and audit['lock']==summary['predictions']
          and audit['schedule']==summary['schedule'],'unverified history')
    for name,pin in audit['files'].items():
        document = directory/'audit'/(name+'.json')
        points = directory/'audit'/(name+'.npy')
        check(sha(document)==pin and sha(points)==read(document)['clouds'],'cloud drift')
        prior.append(np.load(points,allow_pickle=False))


def predecessors(a,reg,part):
    prior = pilot.history(a)
    append_history(prior,a.pilot_dir,pilot.HOME/'summary.json',4)
    model = None
    for stage in PARTS[:PARTS.index(part) if part in PARTS else len(PARTS)]:
        file = HOME/(stage+'-summary.json')
        info = read(file)
        check(info['passed'] and info['physical_coverage'] and info['stage']==stage and
              info['schedule']==sha(PLAN) and info['model']==(sha(model) if model else None),
              'predecessor failed or changed')
        append_history(prior,a.out/stage,file,len(reg['groups'][stage]))
        if stage!='evaluation':
            model = file
    return prior,model


def basic(a,part,report,model):
    group = a.out/part
    sizes = [sum((group/n/f).stat().st_size for f in ('camera.zip','mechanical.zip'))
             for n in report['files']]
    return dict(schedule=a.pin,stage=part,model=sha(model) if model else None,
                scoring=sha(group/'audit/audit.json'),predictions=report['lock'],
                physical_coverage=report['physical_coverage'],counts=report['counts'],
                acquisition=sha(group/'finish.json'),guide_order=BANDS,
                group_bytes=sizes,mechanical=report['mechanical'],qualification=False,online=False,
                minimum_mm=np.min(list(report['min_node_separation_mm'].values()),axis=0).tolist())


def score(a,reg,part,prior,model):
    rows,report = pilot.inspect(a,reg,part,model,prior)
    summary = basic(a,part,report,model)
    if not summary['physical_coverage']:
        summary.update(passed=False,status='INCONCLUSIVE')
    elif part=='train':
        fit = dev.models.fit(rows)
        summary.update(fit,passed=fit['ready'])
    elif part=='calibration':
        selected = dev.models.select(rows,read(model))
        summary.update(selected,passed=selected['ready'])
    else:
        choice = read(model)['selection']
        decision = dev.models.validate(rows,choice,32,26,replay=True)
        summary.update(decision,selection=choice)
    summary.setdefault('status','PASS' if summary['passed'] else 'FAIL')
    path = a.out/part/'summary.json'
    put(path,summary)
    print(part,summary['status'],sha(path))


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('--pilot-dir',required=True,type=Path)
    p.add_argument('--part',required=True,choices=PARTS)
    args = p.parse_args()
    reg = registration(args)
    check(args.action!='register' or args.part=='train','register the complete design first')
    prior,model = predecessors(args,reg,args.part)
    if pilot.start(args,reg,PLAN,args.part,model):
        score(args,reg,args.part,prior,model)
