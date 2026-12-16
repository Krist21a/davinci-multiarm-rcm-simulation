"""Time the native HOLD in parallel with final host checks, always join before WORK."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_hold_transport as prior
from run_phase4_hold_transport import (ROOT,HOME,DATA,read,sha,emit,check,pilot,registry,first,SLOTS,
                                       old,AUX,ROLES,packet,visibility,offline,validate)
import phase4_hold_crop as direct
import phase4_hold_crop_replay as replay

ID = 'phase4_hold_pipeline_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'd9f88989ffc20134b2c4beaf1ba8d0fc26832138bedacebc913c28bae1ca0430'
PREVIOUS = HOME/prior.ID/'transport'
PROOF = HOME/replay.ID


def registration():
    batch = prior.registration()
    cfg = read(SPEC)
    older = read(PREVIOUS/'summary.json')
    proof = read(PROOF/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149830
          and cfg['previous']==sha(PREVIOUS/'summary.json')==sha(prior.OUT/'transport/summary.json')
          and older['scores']==sha(PREVIOUS/'scores.json') and older['timely']==8
          and older['matched']==32 and not older['passed'] and read(prior.OUT/'registration.json')==batch
          and cfg['equivalence']==sha(PROOF/'summary.json')==sha(replay.OUT/'summary.json')
          and proof['passed'] and proof['exact']==64 and proof['tracking']['faster']==24
          and proof['scores']==sha(PROOF/'scores.json') and proof['lock']==sha(PROOF/'lock.json')
          and read(PROOF/'lock.json')['start']==sha(PROOF/'start.json')
          and all(cfg[k]==v for k,v in batch['passive_hold'].items()
                  if k not in ('id','seed_base','procedure','gates')),'unverified pipeline')
    seeds,spans,_,_ = registry.inventory()
    span = (cfg['seed_base'],cfg['seed_base']+cfg['n'])
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise seeds')
    sources = read(PROOF/'start.json')['sources']
    check(all(sha(ROOT/k)==v for k,v in sources.items()) and first.host.packet is packet,'changed crop path')
    paths = [SPEC,Path(__file__),Path(direct.__file__),Path(replay.__file__),Path(replay.audit.__file__),
             ROOT/'scripts/analysis/phase4_hold_pipeline_audit.py',PREVIOUS/'scores.json',PREVIOUS/'summary.json',
             *(PROOF/k for k in ('start.json','lock.json','summary.json','scores.json'))]
    batch['acquisition_sources'].update(sources)
    batch['acquisition_sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    batch.update(stage=ID,passive_hold=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def observe(raw,draw,session,tag,meta,ask):
    # This thread has no simulator or robot object. It may only transform the one issued packet.
    entered = perf_counter_ns()
    arrays = packet.packet(AUX,packet.sensor_arrays(AUX,*raw,draw))
    check(draw.used,'missing noise')
    for a in arrays:
        a.flags.writeable = False
    ready = perf_counter_ns()
    reply = session.measure(tag,meta,arrays,ask,offline.host.K[2],visibility.stage)
    end = perf_counter_ns()
    reply.update(ms=(end-ready)*1.e-6)
    return arrays,reply,(entered,ready,end)


def capture(trial,tag,ask):
    w,p = trial.w,trial.port
    sim = w.sim
    start = perf_counter_ns()
    with patch.dict(packet.VIEWS,{AUX:(1280,960,70)}),ThreadPoolExecutor(max_workers=1) as pool:
        draw = first.host.Draw(pool,trial.aux_rng,AUX)
        stamp = sim.getSimulationTime()
        q,jaws = p.q().copy(),p.grip().copy()
        serial,sensor = w.receiver.sequence,w.cam
        check(tag==ROLES[len(trial.aux)] and serial==old.control.ORDER.index(tag)
              and len(trial.raw)==old.control.STEPS[serial] and not w.markers and p.closed()
              and not p.closures and p.safe() and w.far==.30 and w.audit_plain()==trial.r['plain']
              and np.allclose(w.target_of(w.view),[3,0,.08],atol=1.e-6,rtol=0.),'wrong HOLD pose')
        before = w.camera()
        if not trial.aux:
            trial.native = direct.Session(ROLES,offline.LENS)
        meta = dict(stamp=stamp,cam_R=before[0].tolist(),cam_t=before[1].tolist())
        guarded = perf_counter_ns()
        raw = w.receiver.wide(sensor,stamp,tag)
        captured = perf_counter_ns()
        pending = pool.submit(observe,raw,draw,trial.native,tag,meta,ask)
        scheduled = perf_counter_ns()
        after = w.camera()
        check(sim.getSimulationTime()==stamp==w.receiver.wide_stamp
              and w.cam==sensor and serial==w.receiver.sequence and not w.receiver.failed
              and np.array_equal(q,p.q()) and np.array_equal(jaws,p.grip()) and p.closed() and p.safe()
              and not p.closures and not w.markers and w.audit_plain()==trial.r['plain']
              and all(np.array_equal(a,b) for a,b in zip(before,after,strict=True)),'moved during HOLD')
        checked = perf_counter_ns()
        arrays,result,times = pending.result()
    joined = perf_counter_ns()
    check(sim.getSimulationTime()==stamp==w.receiver.wide_stamp and not w.receiver.failed
          and w.cam==sensor and serial==w.receiver.sequence and result['ids'][-1]['stamp']==stamp
          and not trial.native.failed,'stale joined exposure')
    digest = result['ids'][-1]['source']
    final = perf_counter_ns()
    times = (guarded,captured,scheduled,checked,joined,final,*times)
    clocks = {key:t-start for key,t in zip(('guarded','captured','scheduled','checked','joined','final',
                                           'entered','ready','end'),times,strict=True)}
    # Retain both independent clocks. The reader overlaps part of the physical postcheck.
    row = dict(meta,steps=len(trial.raw),sensor=sensor,q=q.tolist(),jaws=jaws.tolist(),digest=digest,
               shutter=w.receiver.wide_reply,live=result,ns=clocks,elapsed_ms=clocks['final']*1.e-6,
               acquisition_ms=max(clocks['ready'],clocks['checked'])*1.e-6)
    trial.aux[tag] = row,arrays


def worker(port,jobs):
    with patch.multiple(prior,SPEC=SPEC,capture=capture):
        return prior.worker(port,jobs)


def seal():
    with patch.object(prior,'OUT',OUT):
        return prior.seal()


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--predict')
    parser.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,
          'use the fixed F drive location and one worker')
    if args.predict or args.score:
        import phase4_hold_pipeline_audit as audit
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
