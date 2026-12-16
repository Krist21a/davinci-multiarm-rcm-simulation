"""Fresh closed-only 1 mm staging with a short axial reserve and an uninterrupted WORK lens."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_first_stage as parent
from run_phase4_first_stage import (ROOT,DATA,HOME,read,sha,emit,check,registry,pilot,SLOTS,first)
import phase4_first_reserve as control
import phase4_first_once as eye
import phase4_first_once_replay as comparison
import run_phase4_retained_work as retained

ID = 'phase4_first_stage_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
PIN = '6cbde606d553e5c83165e0e340cdd80ae966585f965342af66645e16c087501e'
measure = parent.measured_frame


def registration():
    cfg = read(SPEC)
    batch = parent.registration()
    old = HOME/parent.ID
    archive = HOME/comparison.ID
    summary = read(old/'audit/summary.json')
    proof = read(archive/'summary.json')
    spec = read(archive/'start.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149780 and cfg['n']==4
          and cfg['previous']==sha(old/'lock.json')==summary['lock'] and not summary['passed']
          and cfg['audit']==sha(old/'audit/summary.json') and comparison.design(cfg['audit'])==spec
          and cfg['equivalence']==sha(archive/'summary.json') and proof['passed']
          and proof['scores']==sha(archive/'scores.json') and proof['start']==sha(archive/'start.json')
          and proof['shots']==proof['matched']==summary['shots']==26 and proof['refused']==3
          and retained.SHOTS==len(control.ORDER)==9
          and all(cfg[k]==v for k,v in batch['closed_stage'].items()
                  if k not in ('id','seed_base','previous','audit')),'changed first-stage evidence')
    seeds,spans,_,_ = registry.inventory()
    declared = (cfg['seed_base'],cfg['seed_base']+len(SLOTS))
    check(spans.count(declared)==1 and seeds.intersection(range(*declared))=={declared[0]}
          and all(b<=declared[0] or a>=declared[1] for a,b in spans if (a,b)!=declared),
          'overlapping adjustment seeds')
    lens = retained.HOME/'audit'
    proof = read(lens/'summary.json')
    check(proof['retained']['exact']==18 and sha(lens/'scores.json')==proof['scores']
          and sha(lens/'start.json')==proof['start'] and retained.shutter is first.shutter,
          'changed retained optics')
    batch.update(stage=ID,closed_stage=cfg)
    paths = [SPEC,Path(__file__),Path(control.__file__),Path(retained.__file__),retained.LUA,
             old/'lock.json',old/'audit/summary.json',lens/'summary.json',lens/'scores.json',lens/'start.json',
             *[archive/k for k in ('start.json','scores.json','summary.json')]]
    check(all(sha(ROOT/k)==v for k,v in spec['sources'].items()),'changed sharing method')
    batch['acquisition_sources'].update(spec['sources'])
    for p in paths:
        batch['acquisition_sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    return batch


def measure_session(trial,stream,camera,rng,settings,tag,records,images):
    try:
        return measure(trial,stream,camera,rng,settings,tag,records,images)
    finally:
        if tag in records:
            records[tag]['lens'] = trial.w.receiver.session


class Trial(parent.Trial):
    def handoff(self,data):
        reader = self.w.receiver
        try:
            super().handoff(data)
            check(reader.sequence==retained.SHOTS and not reader.failed,'short WORK session')
        finally:
            data['restored'] = reader.sim.callScriptFunction('releaseWorkLens',reader.script)
            check(data['restored'] is True,'failed to release lens')


def worker(port,jobs):
    with (patch.object(parent.near,'Sequence',control.Sequence),patch.object(parent,'eye',eye),
          patch.object(parent,'Trial',Trial),patch.object(parent,'measured_frame',measure_session),
          patch.object(first.build,'LUA',retained.LUA),patch.object(first.shutter,'Shutter',retained.Retained)):
        return parent.worker(port,jobs)


def seal():
    with patch.object(first,'OUT',OUT):
        return first.seal()


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--score')
    args = parser.parse_args()
    if args.score:
        import phase4_first_stage_audit_v2 as audit
        check(args.out.resolve()==OUT,'wrong batch')
        audit.score(sys.modules[__name__],args.score)
        raise SystemExit(0)
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>4<<30,
          'use a fresh F drive and one dedicated process')
    registered = registration()
    if args.check:
        print('verified',ID,registered['module'],flush=True)
    else:
        pilot.collect(args,registered,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
