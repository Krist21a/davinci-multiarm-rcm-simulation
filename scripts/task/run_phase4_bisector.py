"""Closed-only unprinted trial of the historical optical bisector. No cutter actuation."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_near_stage as prior
from run_phase4_near_stage import ROOT,DATA,HOME,read,sha,emit,check,registry,pilot,SLOTS,first
import phase4_bisector as control
import phase4_bisector_observer as sensor
import phase4_near_stage_audit as parent_audit
import phase4_near_sweep as fixture

ID = 'phase4_bisector_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
PIN = 'f98ebc3747ba5b7f93ac204ce83fd8b6ee6722720d5c7f49a0bffeb00356dbe0'


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    old = HOME/prior.ID
    comparison = HOME/'phase4_near_center_v1/summary.json'
    summary = read(old/'audit/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149760 and cfg['n']==4
          and cfg['previous']==sha(prior.OUT/'lock.json')==sha(old/'lock.json')==summary['lock']
          and read(prior.OUT/'lock.json')==prior.seal()
          and cfg['audit']==sha(old/'audit/summary.json') and summary['passed']
          and summary['audit']==sha(Path(parent_audit.__file__))
          and cfg['comparison']==sha(comparison) and read(comparison)['geometry']['impossible']
          and cfg['order']==list(control.ORDER) and cfg['steps']==list(control.STEPS)
          and all(batch['closed_stage'][k]==cfg[k] for k in
                  ('camera','bands_m','slots','qualification','sensing','scope','gates','near')),
          'unverified source trial')
    seeds,spans,_,_ = registry.inventory()
    declared = (cfg['seed_base'],cfg['seed_base']+len(SLOTS))
    check(spans.count(declared)==1 and seeds.intersection(range(*declared))=={declared[0]}
          and all(b<=declared[0] or a>=declared[1] for a,b in spans if (a,b)!=declared),
          'overlapping stage seeds')
    batch.update(stage=ID,closed_stage=cfg)
    edge = sensor.edge.surface
    check(edge.calibration() and sha(edge.GEOMETRY)==edge.PIN,'unverified rim calibration')
    dependencies = ('closed_channel','closed_profile','rim_profile','blade_profile','open_distance',
                    'open_distance_v2','work_chart_v2','plain_read','closed_surface')
    files = [SPEC,Path(__file__),old/'lock.json',old/'audit/summary.json',comparison,edge.GEOMETRY,
             ROOT/'config/task/phase3_guarded_stop_v1.json',ROOT/'config/task/phase3_midpoint_v1.json',
             ROOT/'scripts/task/run_phase3_first_closure.py',
             *[ROOT/'scripts/vision'/('phase4_'+name+'.py') for name in dependencies],
             *[Path(m.__file__) for m in (control,control.optical,sensor,sensor.edge,edge,parent_audit,fixture)]]
    for path in files:
        batch['acquisition_sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    return batch


def worker(port,jobs):
    with patch.object(prior,'near',control),patch.object(prior,'eye',sensor):
        return prior.worker(port,jobs)


def seal():
    with patch.object(first,'OUT',OUT):
        return first.seal()


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--score')
    args = parser.parse_args()
    if args.score:
        import phase4_bisector_audit as audit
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
