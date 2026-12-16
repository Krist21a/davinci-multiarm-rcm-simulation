"""Fenced, passive HOLD shutters before closed-only visual approach decisions."""
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_first_stage_v2 as old
from run_phase4_first_stage_v2 import ROOT,HOME,DATA,read,sha,emit,check,pilot,registry,first,SLOTS
import phase4_first_stage_audit_v2 as control
import phase4_hold_visibility_v2 as visibility
import phase4_camera_packet as packet

ID = 'phase4_hold_approach_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'd492f95102987075c182628bc4e5ff4114bb0db9090afaa7a57de6d461946c1a'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
AUX = 'passive_hold'
ROLES = old.control.ORDER[:1]+old.control.ORDER[2:]
measure = old.measure_session


def registration():
    cfg = read(SPEC)
    batch = old.registration()
    previous = HOME/old.ID
    diagnostic = HOME/visibility.ID
    report = read(previous/'audit/summary.json')
    observed = read(diagnostic/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['slots']==SLOTS
          and cfg['camera']==[1280,960,70] and cfg['roles']==list(ROLES)
          and cfg['steps']==[old.control.STEPS[old.control.ORDER.index(k)] for k in ROLES]
          and cfg['prior']==sha(previous/'audit/summary.json') and report['passed']
          and report['scores']==sha(previous/'audit/scores.json')
          and report['lock']==sha(previous/'lock.json')==sha(old.OUT/'lock.json')
          and read(old.OUT/'lock.json')==old.seal() and report['audit']==sha(Path(control.__file__))
          and cfg['visibility']==sha(diagnostic/'summary.json') and observed['diagnostic_only']
          and observed['scores']==sha(diagnostic/'scores.json') and observed['lock']==sha(diagnostic/'lock.json')
          and observed['settings'][0]['current']==4 and observed['settings'][0]['accurate']==0
          and packet.FAR==.30 and packet.SIGMA==.0005,'unverified closed approach')
    seeds,spans,_,_ = registry.inventory()
    declared = (cfg['seed_base'],cfg['seed_base']+4)
    check(spans.count(declared)==1 and seeds.intersection(range(*declared))=={declared[0]}
          and all(b<=declared[0] or a>=declared[1] for a,b in spans if (a,b)!=declared),'overlapping seeds')
    sources = read(diagnostic/'start.json')['sources']
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'optical method changed')
    paths = [SPEC,Path(__file__),Path(packet.__file__),Path(control.__file__),Path(control.original.__file__),
             ROOT/'scripts/analysis/phase4_hold_approach_audit.py',Path(visibility.__file__),
             previous/'audit/summary.json',previous/'audit/scores.json',previous/'lock.json',
             *(diagnostic/k for k in ('summary.json','lock.json','start.json','scores.json','score_start.json'))]
    batch['acquisition_sources'].update(sources)
    batch['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    batch.update(stage=ID,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']),
                 passive_hold=cfg)
    return batch


def capture(trial,tag):
    w,p = trial.w,trial.port
    start = perf_counter_ns()
    sim = w.sim
    stamp = sim.getSimulationTime()
    q,jaws = p.q().copy(),p.grip().copy()
    serial,sensor = w.receiver.sequence,w.cam
    check(tag==ROLES[len(trial.aux)] and serial==old.control.ORDER.index(tag)
          and len(trial.raw)==old.control.STEPS[serial] and not w.markers and p.closed()
          and not p.closures and p.safe() and w.far==.30 and w.audit_plain()==trial.r['plain']
          and np.allclose(w.target_of(w.view),[3,0,.08],atol=1.e-6,rtol=0.),'wrong HOLD pose')
    before = w.camera()
    with patch.dict(packet.VIEWS,{AUX:(1280,960,70)}):
        when,raw = packet.acquire(sim,sensor,AUX,trial.aux_rng)
        values = packet.packet(AUX,raw)
    digest = first.optics.fingerprint(values)
    after = w.camera()
    check(sim.getSimulationTime()==stamp==when and w.cam==sensor and serial==w.receiver.sequence
          and np.array_equal(q,p.q()) and np.array_equal(jaws,p.grip()) and p.closed() and p.safe()
          and not p.closures and not w.markers and w.audit_plain()==trial.r['plain']
          and all(np.array_equal(a,b) for a,b in zip(before,after,strict=True)),'moved during HOLD')
    row = dict(stamp=stamp,steps=len(trial.raw),sensor=sensor,q=q.tolist(),jaws=jaws.tolist(),
               digest=digest,cam_R=before[0].tolist(),cam_t=before[1].tolist(),
               acquisition_ms=(perf_counter_ns()-start)*1.e-6)
    trial.aux[tag] = row,values


def measured(trial,stream,camera,rng,settings,tag,records,images):
    if tag in ROLES:
        capture(trial,tag)
    return measure(trial,stream,camera,rng,settings,tag,records,images)


class Trial(old.Trial):
    def handoff(self,data):
        w = self.w
        seed = read(SPEC)['seed_base']+SLOTS.index(w.args.challenge)
        self.aux_rng = np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(1,)))
        self.aux = {}
        data[AUX] = {}
        try:
            super().handoff(data)
        finally:
            for tag,(row,(rgb,z,valid)) in self.aux.items():
                path = w.args.out/('hold_'+tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,rgb=rgb,depth=z,valid=valid)
                data[AUX][tag] = dict(row,sha256=sha(path))


def worker(port,jobs):
    with patch.multiple(old,Trial=Trial,measure_session=measured):
        return old.worker(port,jobs)


def seal():
    with patch.object(old,'OUT',OUT):
        files = old.seal()
    for name in SLOTS:
        folder = OUT/name
        for tag in read(folder/'run.json').get(AUX,{}):
            check(tag in ROLES,'foreign exposure')
            path = folder/('hold_'+tag+'.npz')
            files[path.relative_to(OUT).as_posix()] = sha(path)
    return files


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--predict')
    parser.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,
          'use the fixed F drive location and one worker')
    if args.predict or args.score:
        import phase4_hold_approach_audit as audit
        if args.predict:
            audit.predict(sys.modules[__name__],args.predict)
        else:
            audit.score(sys.modules[__name__],args.score)
        raise SystemExit(0)
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>4<<30,'non-fresh storage')
    registered = registration()
    if args.check:
        print('verified',ID,registered['module'],flush=True)
    else:
        pilot.collect(args,registered,worker)
        check(read(OUT/'registration.json')==registration(),'changed registration')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
