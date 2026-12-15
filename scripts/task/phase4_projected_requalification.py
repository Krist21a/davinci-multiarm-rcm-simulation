"""New prospective cohort after the closed projected acquisition. No retries or optical control."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from pathlib import Path
import sys
import time
from unittest.mock import patch

import phase4_projected_qualification as closed
from phase4_projected_qualification import (ROOT,development,experiment,study,pilot,earlier,check,read,
                                             sha,MODEL,PART)
import run_phase4_projected_batch as batch

ID = 'phase4_projected_qualification_v2'
HOME = ROOT/'validation/task'/ID
PLAN = HOME/'schedule.json'
SPEC = ROOT/'config/learn'/(ID+'.json')
NOTE = closed.HOME/'interruption.json'
ACCOUNT = ROOT/'scripts/analysis/phase4_projected_interruption.py'
SPEC_PIN = '9822ac3c9f51d487d81d80961f86ea488a0f39bc32677c6831b1c7874ebf1ce8'
LIMIT = 6*1024**3


def protocol():
    cfg = read(SPEC)
    note = read(NOTE)
    old = read(closed.SPEC)
    check(sha(SPEC) == SPEC_PIN and cfg['id'] == ID and cfg['range'] == '4224000..4225599'
          and cfg['interruption'] == sha(NOTE) and cfg['salt'] == sha(NOTE)[:32]
          and cfg['closed_schedule'] == sha(closed.PLAN) == note['schedule']
          and note['accounting'] == sha(ACCOUNT) and cfg['model'] == sha(MODEL) == note['model']
          and note['status'] == 'INCONCLUSIVE' and note['sealed']['families'] == note['partial']['family'] == 138
          and not any(note[k] for k in ('predicted','scored','qualified','retry','motion_authority'))
          and all(v == cfg[k] for k,v in old.items() if k not in ('id','salt','range')),
          'prior record or criteria changed')
    return cfg


def points(rows):
    result = set()
    for r in rows:
        point, = {experiment.loads(job)[0] for job in r['jobs'].values()}
        check(point not in result,'duplicated command')
        result.add(point)
    return result


def design(cfg,previous,groups):
    prior = development.pilot_points() | points([r for block in groups.values() for r in block])
    attempted = points(previous[:139])
    listed = points(previous)
    modes = experiment.modes()
    counts = Counter(experiment.tangent(p) for p in prior)
    check(len(prior) == 100 and len(listed) == 300 and len(attempted) == 139 and not prior & listed
          and [r['family'] for r in previous] == list(range(300)),'incomplete exclusion')
    pool = {(x,y) for x in range(166,200) for y in range(178,200)
            if x != y and (x%3,y%3) in modes} - prior - attempted
    selected = []
    for mode in modes.values():
        group = [p for p in pool if experiment.tangent(p) == mode]
        quota = 50-counts[mode]
        check(len(group) >= quota and quota in (37,38),'insufficient pool')
        selected.extend(sorted(group,key=lambda p:(p in listed,study.rank(cfg,'normal',p),p))[:quota])
    ordered = sorted(selected,key=lambda p:(study.rank(cfg,'order',p),p))
    paired = set(sorted(ordered,key=lambda p:(study.rank(cfg,'paired',p),p))[:100])
    rows,seed = [],4224000
    for index,point in enumerate(ordered):
        row = experiment.jobs(index,point,study.offsets(cfg,point,point in paired),seed)
        rows.append(row)
        seed += len(row['jobs'])
    actual = experiment.validate(rows,4224000,1600)
    check(len(pool) == 417 and len(actual) == len(rows) == 300 and seed == 4225600
          and actual == set(ordered) and not actual & (prior | attempted)
          and len(actual-listed) == 254 and len(pool-listed) == 256 and len(actual & listed) == 46
          and set(Counter(experiment.tangent(p) for p in prior|actual).values()) == {50},'changed balance')
    return rows


def registration(a):
    cfg = protocol()
    reg,history = closed.registration(a)
    check(reg == read(closed.PLAN) and len(history) == 900 and len(reg['sources']) == 144,
          'wrong parent model or history')
    rows = design(cfg,reg['groups'][PART],read(development.PLAN)['groups'])
    driver = Path(__file__).with_name('run_phase4_requalification.py')
    for path in (Path(__file__),SPEC,closed.PLAN,NOTE,ACCOUNT,Path(batch.__file__),driver):
        reg['sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    check(all(sha(ROOT/k) == h for k,h in reg['sources'].items()),'changed input')
    return dict(reg,protocol=cfg,groups={PART:rows}),history


class Memory(ctypes.Structure):
    _fields_ = [('length',ctypes.c_uint32),('load',ctypes.c_uint32)]+[
        (name,ctypes.c_uint64) for name in ('physical','available','limit','commit_free',
                                             'virtual','virtual_free','extended')]


def available():
    state = Memory()
    state.length = ctypes.sizeof(state)
    check(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)) != 0,'no memory reading')
    return state.available,state.commit_free


def wait_for_memory():
    while True:
        physical,commit = available()
        print('memory MiB',physical//2**20,commit//2**20,flush=True)
        if min(physical,commit) >= LIMIT:
            return
        time.sleep(60)


def limited_pool(workers):
    check(workers == 4,'logical allocation changed')
    wait_for_memory()
    return ProcessPoolExecutor(max_workers=2)


def stopped(base):
    root = base/closed.ID/PART
    note = read(NOTE)
    check(sha(root/'start.json') == note['start'] and sha(root/'family_137/acquired.json') == note['terminal']
          and sha(root/'family_138/staging/registration.json') == note['partial']['registration']
          and sha(root/'family_138/staging/outcomes.json') == note['partial']['outcomes']
          and sha(base/batch.RUN_ID/'events.jsonl') == note['events']
          and sha(base/batch.RUN_ID/'qualification-acquire.log') == note['log']
          and {x.name for x in root.iterdir()} == {'start.json'}|{f'family_{i:03d}' for i in range(139)},
          'interrupted study changed')


def execute(a):
    check(a.workers == 4 and a.out.resolve() == a.data_root.resolve()/ID
          and a.data_root.resolve().drive.upper() == 'F:' and a.stage_dir.resolve().is_relative_to(
              a.data_root.resolve()) and a.stage_dir.resolve().name == ID+'_stage','wrong destination')
    reg,history = registration(a)
    stopped(a.data_root)
    def score(args,roster):
        with patch.object(earlier,'MODEL',MODEL):
            earlier.score(args,roster,history)
    collector = sys.modules[pilot.pilot.collect.__module__]
    check(collector.ProcessPoolExecutor is ProcessPoolExecutor,'unexpected process pool')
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
