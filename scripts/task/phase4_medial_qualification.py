"""Fixed cohort qualification of the centre surface transect."""
from copy import copy
from pathlib import Path

import phase4_medial_study as study
from phase4_medial_study import ROOT,read,sha,put,check,dev,pilot,BANDS

ID = 'phase4_medial_qualification_v1'
HOME = ROOT/'validation/task'/ID
PLAN = HOME/'schedule.json'
SPEC = ROOT/'config/learn'/(ID+'.json')
PART = 'qualification'
MODEL = study.HOME/'calibration-summary.json'


def design(spec,groups):
    prior = pilot.validate([r for cohort in groups.values() for r in cohort],4201000,768)
    exclude = prior|study.pilot_points()
    points = study.draw(spec,exclude,300)
    pairs = set(sorted(points,key=lambda p:study.rank(spec,'paired',p))[:100])
    rows,low = [],4204000
    for i,point in enumerate(points):
        row = pilot.jobs(i,point,study.offsets(spec,point,point in pairs),low)
        rows.append(row)
        low += len(row['jobs'])
    check(spec['range']=='4204000..4205599' and spec['id']==ID and len(exclude)==100 and low==4205600
          and not pilot.validate(rows,4204000,1600).intersection(exclude),'qualified cohort collision')
    return rows


def registration(a):
    spec = read(SPEC)
    reg = study.registration(a)
    check(sha(study.PLAN)==spec['roster'] and reg==read(study.PLAN)
          and sha(pilot.previous.PLAN)==spec['unchanged_qualification_rule'],'prior design changed')
    paths = [Path(__file__),SPEC,study.PLAN]
    for stage,k in zip(study.PARTS,('training','calibration','development'),strict=True):
        p = study.HOME/(stage+'-summary.json')
        check(sha(p)==spec[k] and read(p)['passed'] and not read(p)['qualification'],'development not passed')
        paths.append(p)
    result = read(paths[-1])
    check(result['selection']==read(MODEL)['selection'] and result['model']==sha(MODEL)
          and read(MODEL)['models']==read(paths[3])['models'],'changed optics')
    old = copy(a)
    old.out = a.development
    prior,model = study.predecessors(old,reg,PART)
    check(len(prior)==496 and model==MODEL,'wrong optical source')
    reg['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    reg.update(groups={PART:design(spec,reg['groups'])},protocol=spec)
    return reg,prior


def decision(rows,choice,physical):
    cases = [dict(dev.models.classify(r,choice,replay=True),family=r['family']) for r in rows]
    results = [pilot.previous.scoring.band_result(cases,j) for j in range(4)]
    complete = physical and all(r['complete'] for r in results)
    if not complete:
        for band in results:
            band.update(passed=False,conditional_upper_95=None)
    passed = complete and all(r['passed'] for r in results)
    return dict(status='PASS' if passed else 'FAIL' if complete else 'INCONCLUSIVE',
                qualification=passed,passed=passed,bands=results,cases=cases,selection=choice)


def score(a,reg,prior):
    rows,report = pilot.inspect(a,reg,PART,MODEL,prior)
    summary = study.basic(a,PART,report,MODEL)
    summary.update(decision(rows,read(MODEL)['selection'],report['physical_coverage']))
    path = a.out/PART/'summary.json'
    put(path,summary)
    print(PART,summary['status'],sha(path))


if __name__=='__main__':
    p = pilot.parser()
    for name in ('pilot-dir','development'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    reg,prior = registration(args)
    if pilot.start(args,reg,PLAN,PART,MODEL):
        score(args,reg,prior)
