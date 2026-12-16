"""Fresh mechanical replay with distinct, preassigned ECM roles and no action authority."""
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_station_offsets as offsets
from run_phase4_station_offsets import ROOT,HOME,DATA,read,sha,emit,check,pilot,registry,SLOTS,sweep
from run_phase4_hold_stations import ROLES,acquire,same_pose
import phase4_station_response as light

ID = 'phase4_station_roles_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'observer'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'dbd717c7b20c55469d98c584bc008eb51e800279b59e0eb18998dbd01d77897f'
OLD = HOME/light.ID
AUDIT = ROOT/'scripts/analysis/phase4_station_roles.py'


def registration():
    cfg = read(SPEC)
    batch = offsets.registration()
    base = batch['sweep']
    summary,lock,design = [read(OLD/(k+'.json')) for k in ('summary','lock','start')]
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149840 and cfg['n']==len(SLOTS)==4
          and all(cfg[k]==base[k] for k in ('views','roles','steps','scope','slots','gates'))
          and cfg['prior']==sha(OLD/'summary.json') and summary['scores']==sha(OLD/'scores.json')
          and summary['lock']==sha(OLD/'lock.json') and lock['start']==sha(OLD/'start.json')
          and design==light.registration() and all(sha(light.OUT/k)==v for k,v in lock['files'].items())
          and not summary['both'] and not summary['late'] and not summary['authority'],'different proposal')
    common = [(i,j,k) for i,k in summary['hold'] for j,s in summary['entry'] if s==k]
    check(common==[(5,9,6)] and cfg['response']==light.SETTINGS[6]
          and cfg['poses']==[base['poses'][i] for i in (0,5,9)],'different optical assignment')
    seeds,spans,_a,_b = registry.inventory()
    span = (cfg['seed_base'],cfg['seed_base']+len(SLOTS))
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    files = [OLD/(k+'.json') for k in ('start','lock','scores','summary')]
    check(all(sha(light.OUT/p.name)==sha(p) for p in files),'changed response study')
    sources = batch['acquisition_sources']
    sources.update(design['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files+[Path(__file__),SPEC,AUDIT]})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different sources')
    batch.update(stage=ID,sweep=cfg)
    return batch


def order(tag):
    check(tag in ROLES,'wrong stop')
    return ((1,('wide',)),(2,('wide','narrow'))) if tag=='arrival' else ((1,('wide',)),)


def visit(trial,tag,seed,cfg,row):
    w,p = trial.w,trial.port
    sim = w.sim
    stamp,q,jaws = sim.getSimulationTime(),p.q().copy(),p.grip().copy()
    sensor,home,initial = w.cam,cfg['poses'][0],w.camera()

    def guard(pose):
        check(sim.getSimulationTime()==stamp and np.array_equal(p.q(),q) and np.array_equal(p.grip(),jaws)
              and p.safe() and p.closed() and not p.closures and w.cam==sensor and w.far==.30
              and not w.markers and w.audit_plain()==trial.r['plain']
              and np.allclose(w.target_of(w.view),pose,atol=1.e-6,rtol=0.),'motion or unsafe exposure')

    guard(home)
    check(len(trial.raw)==cfg['steps'][ROLES.index(tag)],'wrong pause')
    row.update(stamp=stamp,steps=len(trial.raw),sensor=sensor,q=q.tolist(),jaws=jaws.tolist(),stations=[])
    for index,lenses in order(tag):
        pose = cfg['poses'][index]
        t0 = perf_counter_ns()
        check(w.command(w.view,*pose,n=0),'station refused')
        t1 = perf_counter_ns()
        guard(pose)
        R,t = w.camera()
        meta = dict(pose=pose,cam_R=R.tolist(),cam_t=t.tolist(),command_ms=(t1-t0)*1.e-6,
                    index=index,entropy=[seed,index])
        row['stations'].append(meta)
        start = perf_counter_ns()
        for role in lenses:
            meta[role] = acquire(w,tag,index,role,meta['entropy'],stamp)
            check(same_pose((R,t),w.camera()) and sim.getSimulationTime()==stamp,'unpaired cameras')
        end = perf_counter_ns()
        guard(pose)
        meta['guards_ms'] = (start-t1+perf_counter_ns()-end)*1.e-6
    check(w.command(w.view,*home,n=0),'home refused')
    guard(home)
    back = w.camera()
    check(same_pose(initial,back),'camera did not return')
    row.update(return_R=back[0].tolist(),return_t=back[1].tolist())


def worker(port,jobs):
    with patch.object(sweep,'sweep',visit):
        return sweep.worker(port,jobs)


def seal():
    with patch.object(sweep,'OUT',OUT):
        return sweep.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    if args.predict or args.score:
        import phase4_station_roles as audit
        audit.run(sys.modules[__name__],args.predict or args.score,args.score is not None)
        raise SystemExit(0)
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>4<<30,'fresh F directories')
    batch = registration()
    if args.check:
        print('verified',ID,len(batch['acquisition_sources']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
