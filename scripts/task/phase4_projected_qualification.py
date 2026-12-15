"""New qualification of the projected channel. No use of the optical output for motion."""
from collections import Counter
from copy import copy
from pathlib import Path
from unittest.mock import patch

import phase4_projected_study as development
from phase4_projected_study import ROOT,read,sha,check,study,pilot,experiment

earlier = experiment.earlier
ID = 'phase4_projected_qualification_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
PLAN = HOME/'schedule.json'
PART = 'qualification'
MODEL = development.HOME/'calibration-summary.json'


def design(spec,groups):
    prior = experiment.validate([r for group in groups.values() for r in group],4211000,768)
    exclude = prior|development.pilot_points()
    taken = Counter(map(experiment.tangent,exclude))
    quota = {m:50-taken[m] for m in experiment.modes().values()}
    check(len(exclude)==100 and sorted(quota.values())==[37]*4+[38]*4,'invalid historical balance')
    points = development.draw(spec,exclude,quota)
    matched = set(sorted(points,key=lambda p:study.rank(spec,'paired',p))[:100])
    rows,low = [],4214000
    for i,point in enumerate(points):
        row = experiment.jobs(i,point,study.offsets(spec,point,point in matched),low)
        rows.append(row)
        low += len(row['jobs'])
    check(spec['id']==ID and spec['range']=='4214000..4215599' and low==4215600
          and len(rows)==300 and len(matched)==100 and
          not experiment.validate(rows,4214000,1600).intersection(exclude),'conflicting qualification design')
    return rows


def registration(a):
    spec = read(SPEC)
    reg = development.registration(a)
    check(reg==read(development.PLAN) and sha(experiment.PLAN)==spec['pilot_schedule']
          and sha(pilot.previous.PLAN)==spec['unchanged_qualification_rule'],'altered protocol')
    paths = [Path(__file__),SPEC,development.PLAN]
    for part in development.PARTS:
        path = development.HOME/(part+'-summary.json')
        info = read(path)
        check(info['passed'] and info['physical_coverage'] and not info['qualification']
              and not info['online'] and info['stage']==part,'development gate failed')
        paths.append(path)
    result = read(paths[-1])
    check(result['selection']==read(MODEL)['selection'] and result['model']==sha(MODEL)
          and read(MODEL)['models']==read(paths[3])['models'],'changed optical selection')
    previous = copy(a)
    previous.out = a.development
    history,model = development.predecessors(previous,reg,PART)
    check(len(history)==900 and model==MODEL,'wrong reference set')
    reg['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    reg.update(groups={PART:design(spec,reg['groups'])},protocol=spec)
    return reg,history


if __name__=='__main__':
    parser = experiment.parser()
    parser.add_argument('--pilot-dir',required=True,type=Path)
    parser.add_argument('--development',required=True,type=Path)
    args = parser.parse_args()
    reg,prior = registration(args)

    def score(a,roster):
        with patch.object(earlier,'MODEL',MODEL):
            earlier.score(a,roster,prior)

    development.dispatch.execute(args,reg,PLAN,PART,MODEL,prior,score)
