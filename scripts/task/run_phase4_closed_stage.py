"""Simulation-only closed staging from a current ECM image. No blade actuation or READ authority."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import run_phase4_native_support as prior
from run_phase4_native_support import SLOTS,DATA,pilot,cut,pairs,base,check
import run_phase4_window_work as transport
import run_phase4_native_work as interface
from run_phase4_window_work import shutter,window,local,host,build
import phase4_entry_surface_replay as previous
from phase4_entry_surface_replay import archive,reach,sha,read,emit,optics
import phase4_stage_observer as eye
import phase4_closed_stage as stage
import phase4_seed_ledger as registry

ID = 'phase4_closed_stage_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '0cf89d0dd8d85fc6668d7d65f4a4264b8726a8c9466fd45b3b9276d8d262ab74'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
HOME = ROOT/'validation/task'
CONTROL = HOME/prior.ID
EDGE = HOME/'phase4_entry_contour_v2'
Q4 = HOME/'phase4_projected_qualification_v3/summary.json'


def registration():
    cfg = read(SPEC)
    result = read(EDGE/'summary.json')
    qualified = read(Q4)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['slots']==SLOTS
          and cfg['order']==list(stage.ORDER) and cfg['prior']==sha(EDGE/'summary.json')
          and cfg['qualification']==sha(Q4) and qualified['passed'] and qualified['qualification']
          and cfg['fixture']==sha(CONTROL/'summary.json') and result['passed'] and not result['authority']
          and result['ready_with_ik']=={'frozen':4,'calibrated':4} and not result['false_entries'],
          'unverified P1 or qualification evidence')
    pins = {}
    for home in (EDGE,CONTROL,HOME/previous.ID):
        summary = read(home/'summary.json')
        check(sha(home/'lock.json')==summary['lock'] and sha(home/'scores.json')==summary['scores']
              and sha(home/'start.json')==read(home/'lock.json')['start'],'damaged entry history')
        pins.update(read(home/'start.json')['sources'])
    batch = prior.registration()
    check(cfg['bands_m']==[batch['probes'][s]['band'] for s in SLOTS] and cfg['camera']==[3,0,.08]
          and archive.constants() and host.packet.SIGMA==.0005,'changed preparations')
    seeds,spans,_,_ = registry.inventory()
    first = cfg['seed_base']
    declared = (first,first+len(SLOTS))
    check(spans.count(declared)==1 and seeds.intersection(range(*declared))=={first}
          and all(b<=declared[0] or a>=declared[1] for a,b in spans if (a,b)!=declared),'seed overlap')
    exposures = [m for item in read(CONTROL/'start.json')['inputs'].values() for m in item['frames'].values()]
    calibration = {k:exposures[0][k] for k in ('cam_R','cam_t')}
    check(all(all(m[k]==v for k,v in calibration.items()) for m in exposures),'unfixed camera')
    files = [SPEC,Path(__file__),Q4,build.LUA,local.LUA,local.SOURCE,reach.CAL,reach.DESIGN,
             archive.previous.V1/'fit.json',archive.CHART/'registration.json',
             *[Path(m.__file__) for m in (previous,archive,transport,interface,host,host.packet,shutter,local,
                                         window,build,stage,eye,registry,stage.geo,stage.geo.tool_pose,optics,
                                         eye.work.chart,eye.work.bridge,prior,pairs.joint,pilot)],
             *[folder/k for folder in (EDGE,CONTROL,HOME/previous.ID)
               for k in ('start.json','scores.json','summary.json','lock.json')]]
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in pins.items()),'changed source')
    batch['acquisition_sources'].update(pins)
    batch.pop('native_support')
    batch.update(stage=ID,closed_stage=cfg,station=calibration,module=build.verify(transport.BINARY))
    return batch


def measured_frame(trial,stream,camera,rng,settings,tag,records,images):
    w,p = trial.w,trial.port
    sensor = w.cam
    sim = w.sim
    start = perf_counter_ns()
    stamp = sim.getSimulationTime()
    q,jaws = p.q().copy(),p.grip().copy()
    check(not w.markers and p.closed() and not p.closures and p.safe() and w.far==.30
          and w.audit_plain()==trial.r['plain'] and w.receiver.sequence==len(records)
          and w.receiver.sim is sim and np.allclose(w.target_of(w.view),[3,0,.08],atol=1.e-6,rtol=0.),
          'unsafe or wrong view')
    initial = perf_counter_ns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        draw = host.Draw(pool,rng,'work')
        raw,receipt = w.receiver.capture(sensor,stamp,'work')
        captured = perf_counter_ns()
        a,z,valid,pending = host.convert(pool,raw,draw)
        rgb,digest = pending.result()
        arrays = host.packet.packet('work',(rgb,z,valid))
        check(a.result()[0] is rgb and all(not arr.flags.writeable for arr in arrays),'changed buffer')
    converted = perf_counter_ns()
    call = camera.read(arrays)
    sensed = perf_counter_ns()
    row = records[tag] = dict(stamp=stamp,steps=len(trial.raw),q=q.tolist(),jaws=jaws.tolist(),
                              shutter=receipt,digest=digest,call=call)
    images[tag] = arrays
    try:
        row['decision'] = stream.observe(tag,stamp,q,digest,call)
        solved = perf_counter_ns()
        q1 = p.q()
        now = sim.getSimulationTime()
        check(np.array_equal(p.grip(),jaws) and not p.closures and w.cam==sensor and not w.receiver.failed
              and not w.markers and w.receiver.sequence==len(records) and receipt['stamp']==stamp
              and np.allclose(w.target_of(w.view),settings['camera'],rtol=0.,atol=1.e-6),
              'stale exposure')
        closed = bool(p.closed())
        final = perf_counter_ns()
        times = [start,initial,captured,converted,sensed,solved,final]
        row['parts_ns'] = [b-a for a,b in zip(times,times[1:])]
        row['ms'] = (final-start)*1.e-6
        target = stream.consume(now,q1,closed,row['ms'])
        row['consumed'] = True
        return target
    except ValueError as exc:
        row.update(consumed=False,refusal=str(exc),elapsed_ms=(perf_counter_ns()-start)*1.e-6)
        raise


class Trial(pairs.joint.JointTrial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        batch = read(w.args.out.parent/'registration.json')
        cfg = batch['closed_stage']
        pin = pairs.joint.digest(*zip(*self.raw),w.u,w.v,128)
        r.update(preload_sha256=pin,plain=w.audit_plain())
        check(pin==r['expected_preload'] and len(self.raw)==128 and p.ready() and p.safe()
              and not p.closures and r['plain']['skins']==[1196,144]
              and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0,
              'unverified P1 loading')
        seed = cfg['seed_base']+SLOTS.index(w.args.challenge)
        data.update(mode='visual_closed_entry',authorized=False,closures=0,seed=seed,observations={},
                    confirmed=False,returned=False)
        model,limits,_ = reach.constants()
        check(np.allclose(limits,p.limits(),atol=1.e-7,rtol=0.),'unexpected joint limits')
        stream = stage.Sequence(model,limits,batch['station'])
        images = {}
        camera = self.reader
        camera.reset()
        rng = np.random.default_rng(seed)
        w.on_step = self.watch
        try:
            self.phase('reference')
            for tag in stage.ORDER:
                if tag in ('stage','confirm'):
                    w.steps(1)
                self.sample('visual_'+tag,True,0)
                q = measured_frame(self,stream,camera,rng,cfg,tag,data['observations'],images)
                if tag=='stage':
                    check(q is not None and p.ready() and not p.closures,'unexpected staging')
                    self.entry = q.copy()
                    cut.Trial.move(self,q)
                else:
                    check(q is None,'unexpected motion')
                if tag in ('arrival','confirm'):
                    with w.truth.purpose('scoring'):
                        data['scoring_sidecars'][tag] = dict(stamp=w.sim.getSimulationTime(),
                            tcp=cut.grip.matrix(w,w.cutter+'_tcp').tolist())
            check(stream.confirmed and not p.closures and p.closed(),'unconfirmed arrival')
            data['confirmed'] = True
            self.phase('ready')
            cut.Trial.move(self,p.ready_q)
            check(p.ready() and p.safe() and np.array_equal(self.initial,self.sample('ready',True,0)),
                  'failed guarded return')
            data['returned'] = True
        finally:
            w.on_step = None
            data.update(closures=p.closures,closed=p.closed(),ready=p.ready())
            # No disk or label read on the path from the current photograph to the joint command.
            for tag,(rgb,z,valid) in images.items():
                path = w.args.out/(tag+'.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f,rgb=rgb,depth=z,valid=valid)
                data['captures'][tag] = dict(sha256=sha(path),stamp=data['observations'][tag]['stamp'])
            R,t = w.camera()
            data['station_audit'] = dict(cam_R=R.tolist(),cam_t=t.tolist())
        self.phase('release')
        self.aperture(self.grip['open_rad'])
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            edges = self.sample('release_'+str(k),False,0)
            check(p.ready() and p.safe() and not p.closures and np.array_equal(edges,self.initial),
                  'unsafe release')
        self.phase('complete')


def worker(port,jobs):
    module = read(jobs[0][0].out.parent/'registration.json')['module']
    def channel(sim):
        return shutter.channel(sim,build.BUILD/local.DLL,module)
    with (eye.channel(archive.constants()) as reader,patch.object(Trial,'reader',reader,create=True),
          patch.object(interface.pipe,'channel',channel),patch.object(local,'SIZES',(build.SIZE,)),
          patch.object(shutter,'LUA',build.LUA),patch.dict(shutter.VIEWS,work=window.VIEW),
          patch.dict(host.packet.VIEWS,work=window.VIEW),interface.instruments(),
          patch.object(pairs.plain,'PlainWorld',pairs.screen.UncutWorld),patch.object(pairs,'PairTrial',Trial)):
        return pairs.worker(port,jobs)


def seal():
    paths = [OUT/'registration.json',OUT/'outcomes.json']
    for name in SLOTS:
        folder = OUT/name
        log = read(folder/'run.json')
        paths += [folder/'run.json',folder/'result.json']
        paths += [folder/(tag+'.npz') for tag in log['captures']]
        paths += [folder/k for k in ('support.npz','uncut.json','final.json') if (folder/k).exists()]
    return {p.relative_to(OUT).as_posix():sha(p) for p in paths}


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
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
