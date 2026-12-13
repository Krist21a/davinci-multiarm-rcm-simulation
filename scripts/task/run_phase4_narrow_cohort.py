"""Acquire exactly one complete calibration or evaluation cohort after its predecessor."""
from pathlib import Path
import shutil

import run_phase4_narrow_development as live
from run_phase4_narrow_development import pilot,check
import phase4_narrow_models as models
from phase4_narrow_models import blind,sha,read,put,PIN


def verify(split,model,prior):
    stage = {'calibration':'fit','evaluation':'selected'}[split]
    obj = models.bundle(model,stage)
    groups = models.GROUP[:models.GROUP.index(split)]
    check(tuple(obj['audits'])==groups and len(prior)==len(groups),'missing supporting evidence')
    counts = blind.cohorts()
    for name,d in zip(groups,prior,strict=True):
        p = d/'audit.json'
        check(sha(p)==obj['audits'][name],'audit drift')
        report = read(p)
        check(report['physical_coverage'] and report['schedule']==PIN and report['split']==name
              and list(report['files'])==[f'family_{i:03d}' for i in counts[name]],'bad predecessor')
        for k,pin in report['files'].items():
            r = d/(k+'.json')
            check(sha(r)==pin and sha(d/(k+'.npy'))==read(r)['clouds'],'unbound measurement')
    check(read(prior[-1]/'audit.json')['lock']==obj['predictions'],'model prediction binding')
    return obj


def collect(a):
    reg = live.checked(a.build,a.height)
    check(sha(live.REGISTER)==PIN,'changed scheduler')
    obj = verify(a.split,a.model,a.prior)
    ids = live.cohort(reg,a.split)
    check(a.workers==4 and len(ids)==reg['families'][a.split] and not (a.out/a.split).exists(),
          'invalid schedule or occupied split')
    check(shutil.disk_usage(a.out).free>(len(ids)*1.3+8)*1e9,'insufficient recording space')
    registration = a.out/(a.split+'.start.json')
    put(registration,dict(schedule=PIN,model=sha(a.model),predecessors=obj['audits'],families=ids,
                          runner=sha(Path(__file__)),sources=models.sources()))
    tip = live.acquire(a,reg,a.split,ids)
    check(read(registration)['model']==sha(a.model) and read(registration)['sources']==models.sources(),
          'changed model during acquisition')
    put(a.out/(a.split+'.finish.json'),dict(start=sha(registration),chain=tip))
    print('sealed',a.split,tip)


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('split',choices=('calibration','evaluation'))
    for name in ('build','height','model'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prior',type=Path,nargs='+',required=True)
    collect(p.parse_args())
