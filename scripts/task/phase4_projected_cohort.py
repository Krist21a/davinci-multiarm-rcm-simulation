"""Separate prospective cohort following an empty scene setup, with a staging check before launch."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_projected_requalification as prior
from phase4_projected_requalification import (ROOT,development,experiment,study,pilot,earlier,check,read,
                                               sha,MODEL,PART,points,limited_pool,batch)
import phase4_projection as projection
import phase4_height as height

ID = 'phase4_projected_qualification_v3'
HOME = ROOT/'validation/task'/ID
PLAN = HOME/'schedule.json'
SPEC = ROOT/'config/learn'/(ID+'.json')
NOTE = prior.HOME/'interruption.json'
PIN = '157b7f73c1172567dcff7a6ed121220e11ca0375b555fb858baed977412641ff'


def preflight(directory):
    """Run the real height insertion and projection replacement on a minimal source, without a scene."""
    trial = directory.resolve()/'tmp_check'
    code = (height.original()+'\nlocal function tissueStep()\n    for _=1,T.p.iterations do\n'
            '        contactProject()\n        bendTransverse()\n    end\n    contactEnd()\nend\n')
    combined = height.stage(code,trial/height.DLL)
    text = projection.stage(combined,trial/projection.DLL)
    check(text.count(projection.SYMBOL) == 1 and text.count('phase4_height') == 1
          and 'projectP4(T,guideKeys' in text and 'function originalHeight(' in text,
          'staging collision')


def protocol():
    cfg = read(SPEC)
    note = read(NOTE)
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['range'] == '4234000..4235599'
          and sha(NOTE) == cfg['staging_failure'] and sha(NOTE)[:32] == cfg['salt']
          and note['schedule'] == cfg['staging_schedule'] == sha(prior.PLAN)
          and note['status'] == 'INCONCLUSIVE' and len(note['empty_runs']) == 8
          and not any(note[k] for k in ('attempted_family','sealed','images','predicted','scored',
                                         'qualified','retry','motion_authority'))
          and all(cfg[k] == v for k,v in prior.protocol().items() if k not in ('id','range','salt','exclusion')),
          'wrong setup receipt or protocol drift')
    return cfg


def design(cfg):
    groups = read(development.PLAN)['groups']
    initial = development.pilot_points() | points([r for block in groups.values() for r in block])
    old = read(prior.closed.PLAN)['groups'][PART]
    excluded = initial | points(old[:139]) | points(read(prior.PLAN)['groups'][PART][:1])
    listed = points(old)
    modes = experiment.modes()
    counts = Counter(experiment.tangent(p) for p in initial)
    pool = {(x,y) for x in range(166,200) for y in range(178,200)
            if x != y and (x%3,y%3) in modes} - excluded
    check(len(excluded) == 240 and len(pool) == 416,'unexpected pool')
    selected = []
    for mode in modes.values():
        group = [p for p in pool if experiment.tangent(p) == mode]
        quota = 50-counts[mode]
        check(len(group) >= quota and quota in (37,38),'exhausted stratum')
        selected.extend(sorted(group,key=lambda p:(p in listed,study.rank(cfg,'normal',p),p))[:quota])
    paired = set(sorted(selected,key=lambda p:(study.rank(cfg,'paired',p),p))[:100])
    rows,seed = [],4234000
    for i,point in enumerate(sorted(selected,key=lambda p:(study.rank(cfg,'order',p),p))):
        row = experiment.jobs(i,point,study.offsets(cfg,point,point in paired),seed)
        rows.append(row)
        seed += len(row['jobs'])
    actual = experiment.validate(rows,4234000,1600)
    check(len(actual) == len(rows) == 300 and seed == 4235600 and not actual & excluded
          and len(actual-listed) == 253 and len(actual & listed) == 47
          and set(Counter(experiment.tangent(p) for p in initial|actual).values()) == {50},'wrong quota')
    return rows


def registration(a):
    cfg = protocol()
    preflight(a.stage_dir)
    reg,history = prior.registration(a)
    check(reg == read(prior.PLAN) and len(history) == 900,'parent registration drift')
    for path in (Path(__file__),SPEC,prior.PLAN,NOTE,Path(__file__).with_name('run_phase4_projected_cohort.py'),
                 Path(projection.__file__),Path(height.__file__)):
        reg['sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    check(all(sha(ROOT/k) == h for k,h in reg['sources'].items()),'changed source')
    return dict(reg,protocol=cfg,groups={PART:design(cfg)}),history


def verify_stops(base):
    prior.stopped(base)
    folder = base/prior.ID/PART
    logs = base/'phase4_projected_run_v2'
    note = read(NOTE)
    stage = folder/'family_000/staging'
    check({p.name for p in folder.iterdir()} == {'start.json','family_000'}
          and not (stage.parent/'acquired.json').exists() and not list(stage.rglob('*.npz'))
          and sha(logs/'events.jsonl') == note['events'] and sha(logs/'qualification-acquire.log') == note['log']
          and sha(folder/'start.json') == note['start'] and sha(stage/'registration.json') == note['registration']
          and sha(stage/'outcomes.json') == note['outcomes'] and all(sha(stage/k/'run.json') == h
          for k,h in note['empty_runs'].items()),'changed setup records')


def execute(a):
    check(a.workers == 4 and a.out.resolve() == a.data_root.resolve()/ID
          and a.data_root.resolve().drive.upper() == 'F:'
          and a.stage_dir.resolve() == a.data_root.resolve()/protocol()['staging'],'wrong destinations')
    reg,history = registration(a)
    verify_stops(a.data_root)
    def score(args,roster):
        with patch.object(earlier,'MODEL',MODEL):
            earlier.score(args,roster,history)
    collector = sys.modules[pilot.pilot.collect.__module__]
    check(collector.ProcessPoolExecutor is prior.ProcessPoolExecutor,'unexpected process pool')
    with patch.object(collector,'ProcessPoolExecutor',limited_pool):
        development.dispatch.execute(a,reg,PLAN,PART,MODEL,history,score)
    if a.action == 'audit':
        digest,passed = batch.freeze(a.out/PART,HOME,PART,a.pin)
        print('sealed',digest,'qualified',passed,flush=True)
        if not passed:
            raise SystemExit(2)


if __name__ == '__main__':
    parser = experiment.parser()
    for flag in ('pilot-dir','development'):
        parser.add_argument('--'+flag,type=Path,required=True)
    execute(parser.parse_args())
