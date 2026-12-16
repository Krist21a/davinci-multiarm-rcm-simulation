"""Guarded physical ECM comparison at the stops of four sealed optical actions."""
from pathlib import Path
import shutil
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_hold_transport as prior
from run_phase4_hold_transport import (ROOT,HOME,DATA,read,sha,emit,check,pilot,registry,first,SLOTS,
                                       old,ROLES,packet)

ID = 'phase4_hold_stations_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b57be9fb8ab419d082777285c5c630d4dad32c74b60f8d9ececa06897d7d95e1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
ORIGINAL = HOME/prior.ID
ATTRIBUTION = HOME/'phase4_hold_foreground_v1'
STATIONS = ROOT/'config/task/phase4_review_station_v1.json'
pairs,cut = first.pairs,first.cut
ORDER,STEPS = old.control.ORDER,old.control.STEPS
MOVES = old.parent.near.MOVES
release = old.parent.previous.prior.release


def commands(name):
    folder = prior.OUT/name
    source = read(folder/'result.json')
    log = read(folder/'run.json')
    moves = source['moves']
    check(source['outcome']=='completed' and log['returned'] and log['closed'] and not log['closures']
          and len(moves)==5 and all(len(m['q'])==6 and m['closed'] and m['accepted'] for m in moves)
          and all(log['observations'][tag]['consumed'] for tag in ORDER)
          and len(source['monitor'])==207,'incomplete source')
    return [m['q'] for m in moves]


def registration():
    cfg = read(SPEC)
    batch = prior.registration()
    proof = read(ORIGINAL/'audit/summary.json')
    live = read(ORIGINAL/'transport/summary.json')
    rgb = read(ATTRIBUTION/'summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['n']==len(SLOTS)==4 and cfg['slots']==SLOTS
          and cfg['prior']==sha(prior.OUT/'lock.json')==sha(ORIGINAL/'lock.json')==proof['lock']
          and read(prior.OUT/'lock.json')==prior.seal() and read(prior.OUT/'registration.json')==batch
          and cfg['audit']==sha(ORIGINAL/'audit/summary.json') and proof['passed']
          and proof['scores']==sha(ORIGINAL/'audit/scores.json') and proof['support_steps']==828
          and cfg['live']==sha(ORIGINAL/'transport/summary.json') and not live['passed']
          and live['matched']==32 and live['complete']==0 and live['scores']==sha(ORIGINAL/'transport/scores.json')
          and cfg['foreground']==sha(ATTRIBUTION/'summary.json') and rgb['direction']['approach_rgb']==64
          and rgb['scores']==sha(ATTRIBUTION/'scores.json') and rgb['synthetic'],'changed prior')
    check(cfg['roles']==list(ROLES) and cfg['steps']==[STEPS[ORDER.index(t)] for t in ROLES]
          and tuple(MOVES)==tuple(old.parent.near.DWELLS)==('stage','confirm','verify','settled')
          and cfg['poses'][0]==batch['closed_stage']['camera'] and cfg['poses'][1:10]==read(STATIONS)['poses']
          and len(set(map(tuple,cfg['poses'])))==len(cfg['poses'])==16
          and cfg['views']==dict(wide=[1280,960,70],narrow=batch['acquisition']['views']['review'])
          and packet.SIGMA==.0005 and packet.FAR==.30,'wrong camera')
    seeds,spans,_,_ = registry.inventory()
    span = (cfg['seed_base'],cfg['seed_base']+cfg['n'])
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'seed conflict')
    files = [SPEC,Path(__file__),STATIONS,Path(prior.__file__),Path(old.parent.previous.prior.__file__),
             Path(pairs.screen.__file__),Path(packet.__file__),ORIGINAL/'lock.json',
             *(folder/(name+'.json') for folder in (ORIGINAL/'audit',ORIGINAL/'transport',ATTRIBUTION)
               for name in ('summary','scores'))]
    batch['acquisition_sources'].update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    batch.update(stage=ID,sweep=cfg,closed_commands={name:commands(name) for name in SLOTS})
    return batch


def same_pose(a,b):
    return all(np.shape(x)==np.shape(y) and np.allclose(x,y,rtol=0.,atol=1.e-8)
               for x,y in zip(a,b,strict=True))


def acquire(w,tag,index,role,seed,stamp):
    start = perf_counter_ns()
    lens = ('wide','narrow').index(role)
    subkey = ROLES.index(tag),lens
    rng = np.random.default_rng(np.random.SeedSequence(seed,spawn_key=subkey))
    when,arrays = packet.acquire(w.sim,w.cam,role,rng)
    arrays = packet.packet(role,arrays)
    check(when==stamp,'stale sweep frame')
    digest = first.optics.fingerprint(arrays)
    end = perf_counter_ns()
    path = w.args.out/'sweep'/f'{index:02}_{tag}_{role}.npz'
    with path.open('xb') as f:
        np.savez(f,rgb=arrays[0],depth=arrays[1],valid=arrays[2])
    pin = sha(path)
    return dict(file=path.name,sha256=pin,digest=digest,noise=list(subkey),
                acquisition_ms=(end-start)*1.e-6,store_ms=(perf_counter_ns()-end)*1.e-6)


def sweep(trial,tag,seed,cfg,row):
    w,p = trial.w,trial.port
    sim = w.sim
    stamp,q,jaws = sim.getSimulationTime(),p.q().copy(),p.grip().copy()
    home = cfg['poses'][0]
    initial = w.camera()
    sensor = w.cam
    def guard(pose):
        check(sim.getSimulationTime()==stamp and np.array_equal(p.q(),q) and np.array_equal(p.grip(),jaws)
              and p.safe() and p.closed() and not p.closures and w.cam==sensor and w.far==.30
              and not w.markers and w.audit_plain()==trial.r['plain']
              and np.allclose(w.target_of(w.view),pose,atol=1.e-6,rtol=0.),'motion or unsafe exposure')
    guard(home)
    check(len(trial.raw)==cfg['steps'][ROLES.index(tag)],'wrong pause')
    row.update(stamp=stamp,steps=len(trial.raw),sensor=sensor,q=q.tolist(),jaws=jaws.tolist(),stations=[])
    for i,pose in enumerate(cfg['poses']):
        t0 = perf_counter_ns()
        if i:
            check(w.command(w.view,*pose,n=0),'station refused')
        t1 = perf_counter_ns()
        guard(pose)
        R,t = w.camera()
        meta = dict(pose=pose,cam_R=R.tolist(),cam_t=t.tolist(),command_ms=(t1-t0)*1.e-6)
        row['stations'].append(meta)
        start = perf_counter_ns()
        for role in (('wide','narrow') if tag=='arrival' else ('wide',)):
            meta[role] = acquire(w,tag,i,role,seed,stamp)
            check(same_pose((R,t),w.camera()) and sim.getSimulationTime()==stamp,'unpaired cameras')
        end = perf_counter_ns()
        guard(pose)
        meta['guards_ms'] = (start-t1+perf_counter_ns()-end)*1.e-6
    check(w.command(w.view,*home,n=0),'home refused')
    guard(home)
    back = w.camera()
    check(same_pose(initial,back),'camera did not return')
    row.update(return_R=back[0].tolist(),return_t=back[1].tolist())


class Trial(pairs.joint.JointTrial):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        batch = read(w.args.out.parent/'registration.json')
        name = w.args.challenge
        cfg = batch['sweep']
        targets = batch['closed_commands'][name]
        pin = pairs.joint.digest(*zip(*self.raw),w.u,w.v,128)
        r.update(preload_sha256=pin,plain=w.audit_plain())
        check(pin==r['expected_preload'] and len(self.raw)==128 and p.ready() and p.safe()
              and p.closed() and not p.closures and r['plain']['skins']==[1196,144]
              and r['plain']['removed']==['psm2_TipMarker'] and not r['plain']['axis_spheres']
              and np.allclose(targets[-1],p.ready_q,atol=1.e-6,rtol=0.),'unverified initial state')
        seed = cfg['seed_base']+SLOTS.index(name)
        data.update(mode='passive_station_replay',authorized=False,seed=seed,stops={},returned=False)
        (w.args.out/'sweep').mkdir()
        w.on_step = self.watch
        try:
            self.phase('reference')
            with patch.dict(packet.VIEWS,cfg['views']):
                for i,tag in enumerate(ORDER):
                    if tag in MOVES:
                        w.steps(1)
                    self.sample('visual_'+tag,True,0)
                    check(len(self.raw)==STEPS[i] and p.closed() and p.safe() and not p.closures,
                          'changed stop')
                    if tag in ROLES:
                        record = data['stops'][tag] = {}
                        sweep(self,tag,seed,cfg,record)
                    if tag in MOVES:
                        q = np.asarray(targets[MOVES.index(tag)],float)
                        if tag=='stage':
                            check(p.ready(),'unexpected entry')
                            self.entry = q.copy()
                        if tag=='settled':
                            check(np.array_equal(q,self.entry),'wrong park')
                        cut.Trial.move(self,q)
            self.phase('ready')
            cut.Trial.move(self,p.ready_q)
            check(p.ready() and p.safe() and p.closed() and not p.closures
                  and np.array_equal(self.initial,self.sample('ready',True,0)),'wrong return')
            data['returned'] = True
        finally:
            w.on_step = None
            data.update(closures=p.closures,closed=p.closed(),ready=p.ready())
        release(self)


def worker(port,jobs):
    with patch.object(pairs.plain,'PlainWorld',pairs.screen.UncutWorld),patch.object(pairs,'PairTrial',Trial):
        return pairs.worker(port,jobs)


def seal():
    files = [OUT/'registration.json',OUT/'outcomes.json']
    for name in SLOTS:
        folder = OUT/name
        files += [folder/k for k in ('run.json','result.json','support.npz','uncut.json','final.json')
                  if (folder/k).exists()]
        files += sorted((folder/'sweep').glob('*.npz'))
    return {f.relative_to(OUT).as_posix():sha(f) for f in files}


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE
          and not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>14<<30,'use fresh F directories')
    batch = registration()
    if args.check:
        print('verified',ID,len(batch['sweep']['poses']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
