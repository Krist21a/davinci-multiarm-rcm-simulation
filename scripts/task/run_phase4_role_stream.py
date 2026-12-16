"""Closed-only live WORK with two prespecified shadow readers on the same unmarked ECM."""
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_station_roles as prior
from run_phase4_station_roles import ROOT,HOME,DATA,read,sha,emit,check,pilot,registry,SLOTS,ROLES,light,order
import run_phase4_hold_pipeline as motion
from run_phase4_hold_transport import first,old,lens,packet,WORKER,visibility
import phase4_fixed_response_replay as proof
import phase4_role_capture as camera
from phase4_role_capture import build,response,sensor
import phase4_station_roles as optics

ID = build.ID
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'observer'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '7a4ca684fedb006b4c65edb32fc647540857f3476cc1948c64b7ff55078d1376'
GRID = HOME/ID/'calibration.json'
CAL = read(GRID)
METHOD = ROOT/'scripts/analysis/phase4_role_stream.py'
REPLAY = HOME/prior.ID/'observer'
measure = old.measure_session


def registration():
    cfg = read(SPEC)
    prev = read(prior.SPEC)
    batch = motion.registration()
    records = proof.registration()
    base,gain = read(REPLAY/'summary.json'),read(HOME/proof.ID/'summary.json')
    home = HOME/ID/'build'
    binary = build.verify(cfg['build'])
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149850 and cfg['n']==4
          and sha(GRID)==cfg['calibration'] and CAL==read(GRID) and CAL['initial']==batch['station']
          and CAL['source']==records['motion'] and sha(prior.SPEC)==prior.PIN
          and all(cfg[k]==prev[k] for k in ('slots','poses','steps','views','roles','response','n'))
          and list(CAL['stops'])==list(ROLES) and cfg['slots']==SLOTS
          and cfg['views']=={k:list(v) for k,v in camera.VIEWS.items()}
          and cfg['motion']==sha(HOME/motion.ID/'transport/summary.json')
          and cfg['previous']==records['prior']==sha(REPLAY/'summary.json')
          and base['physical'] and base['near']==16 and not base['passed'] and base['paired']==4
          and base['timely_hold']==31 and cfg['gain']==sha(HOME/proof.ID/'summary.json')
          and read(HOME/proof.ID/'start.json')==records and gain['passed'] and gain['exact']==64
          and gain['scores']==sha(HOME/proof.ID/'scores.json') and gain['lock']==sha(HOME/proof.ID/'lock.json')
          and read(HOME/proof.ID/'lock.json')['start']==sha(HOME/proof.ID/'start.json')
          and all(sha(home/k)==sha(build.BUILD/k) for k in ('start.json','summary.json')),
          'unverified role calibration or motion control')
    lock = read(prior.OUT/'lock.json')
    for n in SLOTS:
        key = n+'/run.json'
        check(sha(prior.OUT/key)==lock[key],'changed calibration record')
        stops = read(prior.OUT/key)['stops']
        check(list(stops)==list(ROLES) and all(
              CAL['stops'][k]==dict(home=dict(cam_R=s['return_R'],cam_t=s['return_t']),
                                    views=[dict(cam_R=v['cam_R'],cam_t=v['cam_t']) for v in s['stations']])
              and prior.same_pose(sensor.validate_camera(CAL['stops'][k]['home']),
                                  sensor.validate_camera(CAL['initial'])) for k,s in stops.items()),
              'unrepeatable station')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    files = [SPEC,Path(__file__),Path(camera.__file__),METHOD,GRID,home/'start.json',home/'summary.json',
             HOME/motion.ID/'transport/summary.json',Path(optics.__file__),Path(proof.__file__),
             *(HOME/proof.ID/(k+'.json') for k in ('start','lock','scores','summary'))]
    sources = batch['acquisition_sources']
    sources.update(records['sources'])
    sources.update(read(home/'start.json')['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    batch.pop('passive_hold')
    batch.update(stage=ID,sweep=cfg,module=binary,
                 closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


def expected(tag):
    return CAL['stops']['reference' if tag=='stage' else tag]['home']


def check_camera(actual,wanted):
    check(all(np.array_equal(x,y) for x,y in zip(actual,sensor.validate_camera(wanted),strict=True)),
          'unregistered camera pose')


class Calibrated(old.control.Sequence):
    def observe(self,tag,stamp,q,digest,call):
        # This is the measured hand-eye transform for this exact physical stop, never a tissue label.
        r,t = sensor.validate_camera(expected(tag))
        self.base.R,self.base.t = r.copy(),t.copy()
        return super().observe(tag,stamp,q,digest,call)


def visit(trial,tag):
    start = perf_counter_ns()
    w,p,cfg = trial.w,trial.port,trial.config
    sim = w.sim
    stamp,q,jaws = sim.getSimulationTime(),p.q().copy(),p.grip().copy()
    number = ROLES.index(tag)
    cam,home = w.cam,cfg['poses'][0]
    def guard(pose):
        check(sim.getSimulationTime()==stamp and np.array_equal(p.q(),q) and np.array_equal(p.grip(),jaws)
              and p.safe() and p.closed() and not p.closures and w.cam==cam and w.far==.30
              and w.receiver.sequence==old.control.ORDER.index(tag) and not w.receiver.failed
              and not w.markers and w.audit_plain()==trial.r['plain']
              and np.allclose(w.target_of(w.view),pose,atol=1.e-6,rtol=0.),'motion or unsafe exposure')
    check(number==len(trial.stops) and len(trial.raw)==cfg['steps'][number],'wrong stop')
    guard(home)
    check_camera(w.camera(),expected(ROLES[number-1]) if number else CAL['initial'])
    stop = trial.stops[tag] = dict(stamp=stamp,steps=len(trial.raw),sensor=cam,
                                  q=q.tolist(),jaws=jaws.tolist(),stations=[])
    for index,lenses in order(tag):
        pose = cfg['poses'][index]
        t0 = perf_counter_ns()
        check(w.command(w.view,*pose,n=0),'camera refused')
        t1 = perf_counter_ns()
        guard(pose)
        measured = w.camera()
        check_camera(measured,CAL['stops'][tag]['views'][index-1])
        meta = dict(pose=pose,cam_R=measured[0].tolist(),cam_t=measured[1].tolist(),index=index,
                    entropy=[trial.seed,index],command_ms=(t1-t0)*1.e-6)
        stop['stations'].append(meta)
        entered = perf_counter_ns()
        images = {}
        for kind in lenses:
            arrays,record = camera.expose(w,tag,index,kind,stamp,trial.seed)
            meta[kind] = record
            images[kind] = arrays
            trial.optical.append((record,arrays))
            check_camera(w.camera(),meta)
            check(sim.getSimulationTime()==stamp,'moved during exposure')
        end = perf_counter_ns()
        guard(pose)
        meta['guards_ms'] = (entered-t1+perf_counter_ns()-end)*1.e-6
        meta_frame = dict(stamp=stamp,cam_R=meta['cam_R'],cam_t=meta['cam_t'],digest=meta['wide']['digest'])
        before = perf_counter_ns()
        if index==1:
            event = trial.native.measure(tag,meta_frame,images['wide'],trial.ask,
                                         sensor.host.K[2],visibility.stage)
            event['ms'] = (perf_counter_ns()-before)*1.e-6
            stop['hold'] = event
        else:
            stop['entry'] = camera.read_entry(trial.pipe,trial.narrow,meta_frame,images['wide'],images['narrow'])
        check_camera(w.camera(),meta)
        check(sim.getSimulationTime()==stamp,'stale optical result')
    returning = perf_counter_ns()
    check(w.command(w.view,*home,n=0),'home refused')
    guard(home)
    back = w.camera()
    check_camera(back,expected(tag))
    final = perf_counter_ns()
    stop.update(return_R=back[0].tolist(),return_t=back[1].tolist(),
                return_ms=(final-returning)*1.e-6,elapsed_ms=(final-start)*1.e-6)


def measured(trial,stream,reader,rng,settings,tag,records,images):
    if tag in ROLES:
        visit(trial,tag)
    check_camera(trial.w.camera(),expected(tag))
    return measure(trial,stream,reader,rng,settings,tag,records,images)


class Trial(old.Trial):
    def handoff(self,data):
        self.config = read(SPEC)
        self.ask,self.pipe,self.narrow = self.channels
        self.native = response.Session(proof.LENS)
        self.stops = data['stops'] = {}
        self.optical = []
        self.seed = self.config['seed_base']+SLOTS.index(self.w.args.challenge)
        folder = self.w.args.out/'sweep'
        folder.mkdir()
        try:
            with patch.dict(packet.VIEWS,camera.VIEWS):
                super().handoff(data)
                check(self.w.receiver.count==10 and len(self.optical)==10,'short paired record')
        finally:
            for meta,arrays in self.optical:
                start = perf_counter_ns()
                path = folder/meta['file']
                with path.open('xb') as stream:
                    np.savez(stream,rgb=arrays[0],depth=arrays[1],valid=arrays[2])
                meta.update(sha256=sha(path),store_ms=(perf_counter_ns()-start)*1.e-6)


def worker(port,jobs):
    models,selection = sensor.host.parameters()
    with (sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask,
          sensor.ADAPTER.run.__globals__['channel']() as pipe,
          sensor.host.projected.channel(models,selection) as narrow,
          patch.object(Trial,'channels',(ask,pipe,narrow),create=True),
          patch.multiple(old,Trial=Trial,measure_session=measured),
          patch.object(old.control,'Sequence',Calibrated),
          patch.multiple(lens,Retained=camera.Reader,LUA=build.COMBINED),
          patch.object(first.build,'BUILD',build.BUILD)):
        return old.worker(port,jobs)


def seal():
    with patch.object(first,'OUT',OUT):
        files = first.seal()
    for name in SLOTS:
        for path in sorted((OUT/name/'sweep').glob('*.npz')):
            files[path.relative_to(OUT).as_posix()] = sha(path)
    return files


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    if args.predict or args.score:
        import phase4_role_stream as audit
        audit.run(sys.modules[__name__],args.predict or args.score,args.score is not None)
        raise SystemExit(0)
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        print('verified',ID,len(batch['acquisition_sources']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
