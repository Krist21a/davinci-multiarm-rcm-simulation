"""Balanced development for the independent projected-surface experiment."""
from functools import partial
from pathlib import Path
from unittest.mock import patch

import phase4_projected_pilot as experiment
import phase4_projected_audit as dispatch
from phase4_projected_pilot import ROOT,read,sha,check,study,pilot

ID = 'phase4_projected_development_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
PLAN = HOME/'schedule.json'
PARTS = study.PARTS


def pilot_points():
    return set(map(tuple,read(experiment.SPEC)['corners_um']))


def draw(spec,excluded,quotas):
    """One disjoint residue class per signed tangent combination, no output-dependent draws."""
    classes = experiment.modes()
    check(set(quotas)==set(classes.values()) and all(type(n) is int and n>=0 for n in quotas.values()),
          'wrong loading quotas')
    slots = {mode:[] for mode in quotas}
    for x in range(166,200):
        for y in range(178,200):
            mode = classes.get((x%3,y%3))
            if mode and x!=y and (x,y) not in excluded:
                slots[mode].append((x,y))
    points = []
    for mode,pool in slots.items():
        check(len(pool)>=quotas[mode],'exhausted loading cell')
        points.extend(sorted(pool,key=lambda p:study.rank(spec,'normal',p))[:quotas[mode]])
    return sorted(points,key=lambda p:study.rank(spec,'order',p))


def design(spec):
    check(spec['id']==ID and spec['range']=='4211000..4211767'
          and spec['families']==dict(train=48,calibration=16,evaluation=32),'split drift')
    excluded = pilot_points()
    groups,rows = {},[]
    for part,n in zip(PARTS,(6,2,4),strict=True):
        selected = draw(spec,excluded,dict.fromkeys(experiment.modes().values(),n))
        check(len(selected)==spec['families'][part],'imbalanced mixture')
        group = groups[part] = []
        for point in selected:
            i = len(rows)
            item = experiment.jobs(i,point,study.offsets(spec,point),4211000+i*8)
            rows.append(item)
            group.append(item)
        excluded.update(selected)
    check(len(excluded)==100 and experiment.validate(rows,4211000,768)==excluded-pilot_points(),
          'changed development draws')
    return groups


def registration(a):
    spec = read(SPEC)
    summary = experiment.HOME/'summary.json'
    result = read(summary)
    check(sha(experiment.PLAN)==spec['pilot_schedule']==result['schedule']
          and experiment.register(a)==read(experiment.PLAN)
          and sha(summary)==spec['pilot'] and result['passed'] and result['all_bound']
          and not result['qualification'] and not result['online']
          and result['predictions']==sha(experiment.HOME/'lock.json')
          and result['scoring']==sha(experiment.HOME/'audit.json'),'unverified pilot')
    reg = experiment.sources(a)
    files = [SPEC,Path(__file__),Path(dispatch.__file__),dispatch.RECOVERY,
             experiment.PLAN,summary,experiment.HOME/'audit.json',
             experiment.HOME/'lock.json']
    reg['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(reg,protocol=spec,groups=design(spec))


def predecessors(a,reg,part):
    prior = experiment.history(a)
    # Reuse the existing chain checks, but bind all paths to this third experiment.
    with patch.multiple(study,HOME=HOME,PLAN=PLAN), \
         patch.multiple(pilot,HOME=experiment.HOME,history=lambda _:prior):
        history,model = study.predecessors(a,reg,part)
    before = PARTS[:PARTS.index(part) if part in PARTS else len(PARTS)]
    check(len(history)==804+sum(len(reg['groups'][k]) for k in before),'missing predecessor')
    return history,model


if __name__=='__main__':
    parser = experiment.parser()
    parser.add_argument('--pilot-dir',required=True,type=Path)
    parser.add_argument('--part',required=True,choices=PARTS)
    args = parser.parse_args()
    check(args.action!='register' or args.part=='train','lock all three splits together')
    roster = registration(args)
    past,bundle = predecessors(args,roster,args.part)
    score = partial(study.score,part=args.part,prior=past,model=bundle)
    dispatch.execute(args,roster,PLAN,args.part,bundle,past,score)
