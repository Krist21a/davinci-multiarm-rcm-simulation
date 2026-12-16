"""Inspect the collision table in a stopped copy of the actual articulated task scene."""
from hashlib import sha256
from pathlib import Path
import re

import run_phase4_ecm_groups as attempt
from run_phase4_ecm_groups import ROOT,HOME,DATA,read,sha,emit,check,pilot,pairs,SLOTS
from run_phase3_bilateral_vision import optics
import articulation
import simtools

ID = 'phase4_ecm_inventory_v1'
OUT = DATA/ID
CONFIG = ROOT/'config/instruments/collision_pairs.json'
FIXTURE = pilot.base.FIXTURE.with_name('registration.json')
SCENE = ROOT/read(FIXTURE)['plan']['scene']


def expected():
    return articulation.append_yaw_collision_pairs(read(CONFIG)['labels'],['psm1','psm2','psm3'])


def table(line):
    prefix = 'COLLISION_PAIRS='
    check(line.startswith(prefix),'different controller layout')
    rows = re.findall(r'\{"([A-Za-z0-9_.-]+)","([A-Za-z0-9_.-]+)"\}',line)
    check(rows and prefix+simtools.lua(rows)==line,'unparsed pair')
    return [list(pair) for pair in rows]


def subset(labels):
    out = [tuple(row) for row in labels if any(k.startswith('ecm_') for k in row)]
    check(len(out)==len(set(tuple(sorted(pair)) for pair in out)),'duplicate')
    return out


def history():
    path = attempt.OUT
    files = [path/'registration.json',path/'outcomes.json']
    check(read(path/'registration.json')==attempt.registration()
          and read(path/'outcomes.json')==dict.fromkeys(SLOTS,'infrastructure_error')
          and not (path/'lock.json').exists(),'unexpected prior result')
    for slot in SLOTS:
        result = read(path/slot/'result.json')
        check(len(result['monitor'])==128 and 'phase4GroupBegin' in result['traceback']
              and result['dedicated']['exited'] and result['dedicated']['ports_free']
              and result['run_sha256']==sha(path/slot/'run.json'),'different interruption')
        files.extend(path/slot/(key+'.json') for key in ('run','result'))
    return {f.relative_to(path).as_posix():sha(f) for f in files}


def inventory():
    files = [Path(__file__),Path(articulation.__file__),Path(simtools.__file__),CONFIG,SCENE,FIXTURE,
             attempt.LUA,attempt.CONFIG,Path(attempt.__file__)]
    return dict(id=ID,prior=history(),sources={f.relative_to(ROOT).as_posix():sha(f) for f in files},
                design='Stopped task scene copy only. Parse every collision entry as data, require '
                       'an exact re-serialization before reporting it. Compare against base, instrument '
                       'and articulated tables. No simulation start, movement or camera. No qualification.')


def inspect(args):
    check(args.out.resolve()==args.stage_dir.resolve()==OUT and args.port==24780
          and args.host=='127.0.0.1' and SCENE==simtools.ARTICULATED_SCENE,'unexpected scene or output')
    plan = inventory()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    with optics.lane.dedicated(args.launch_simulator,args.port,OUT/'simulator.log') as proc:
        client,sim = simtools.connect(args)
        copied = simtools.load_scene(client,sim,args,SCENE,'stopped.ttt')
        check(sim.getSimulationState()==sim.simulation_stopped and sha(copied)==sha(SCENE),'different scene')
        code = sim.getStringProperty(simtools.aliases(sim)['RCMController'],'code').replace('\r\n','\n')
        check(sim.getSimulationState()==sim.simulation_stopped,'simulation started')
        line = code.splitlines()[1]
        actual = table(line)
        check(proc['exited'] is False,'lost instance')
    stats = {}
    entries = subset(actual)
    for name,labels in [('base',read(attempt.CONFIG)['labels']),('instruments',read(CONFIG)['labels']),
                        ('articulated',expected())]:
        group = subset(labels)
        stats[name] = dict(size=len(group),missing=len(set(entries)-set(group)),
                           extra=len(set(group)-set(entries)),identical=actual==labels)
    check(inventory()==plan and proc['exited'] and proc['ports_free'],'unfinished audit')
    report = dict(start=sha(OUT/'start.json'),scene=sha(SCENE),line=sha256(line.encode()).hexdigest(),
                  total=len(actual),ecm=len(entries),sources=stats,exited=True,authority=False,qualification=False)
    emit(OUT/'summary.json',report)
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    inspect(pilot.parser().parse_args())
