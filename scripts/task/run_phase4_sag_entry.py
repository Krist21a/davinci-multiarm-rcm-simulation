"""Dry, guarded out-of-plane excursion using real bilateral contact in the simulated sheet."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_entry_challenge as challenge
from run_phase4_entry_offset import DATA,ROOT,PORTS,check,read,sha,write,pilot,CUT,UNCUT,parent

fixture = challenge.original
prior = fixture.original
motion = pilot.live.tension
ID = 'phase4_sag_entry_v1'
OUT = DATA/ID
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/task'/(ID+'.json')
STAGE = DATA/(ID+'_stage')
PIN = '9cc26f4ce201e7ea25c4c926dc6a31de85ff4de74e6632125860b51ec4ae658d'
SLOT = 'view_5'
KEYS = [f'{i:03d}_work' for i in range(9)]
LEVELS = [f'level_{i}' for i in range(9)]
ARMS = ('psm1','psm3')


def plan():
    check(sha(SPEC)==PIN,'changed excursion plan')
    return read(SPEC)


def ramp(start,end,count):
    check(type(count) is int and count==20 and type(start) is int and type(end) is int
          and 0<=min(start,end)<max(start,end)<=1000 and abs(end-start)==250,'wrong ramp')
    return [start+(end-start)*i/count for i in range(1,count+1)]


def registration():
    spec = plan()
    start,batch = challenge.registration()
    result = challenge.HOME/'estimates/summary.json'
    check(sha(result)==spec['prior'] and read(result)['passed'] and not read(result)['online']
          and spec['qualification_plan']==sha(fixture.PLAN) and spec['id']==ID and spec['slot']==SLOT
          and spec['reference']==sha(prior.VIEWS/'registration.json')
          and batch['probes'][SLOT]['band'] is None and batch['probes'][SLOT]['yaw_deg']==3.1
          and tuple(CUT.SIDES)==ARMS,'invalid fixed condition')
    sources = dict(start['sources'])
    files = (SPEC,Path(__file__),Path(motion.__file__),Path(challenge.__file__),result,
             ROOT/'scripts/analysis/phase4_entry_challenge_replay.py')
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    reference = read(prior.VIEWS/SLOT/'result.json')
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'source changed')
    return dict(protocol=spec,keys=KEYS,sources=sources,preload=reference['preload_sha256'],
                reference=sha(prior.VIEWS/SLOT/'result.json'),ports=list(PORTS)),batch


def paired_step(trial,depth_um):
    w,p = trial.w,trial.port
    check(0.<=depth_um<=1000. and p.closed() and p.safe() and not p.closures
          and np.allclose(p.q(),trial.entry,atol=1.e-6,rtol=0.),'cutter not parked')
    commands = {}
    timestamp = w.sim.getSimulationTime()
    for arm in ARMS:
        point = trial.target(arm,trial.pull)-depth_um*1.e-6*trial.normal
        commands[arm] = motion.joint_solution(w,arm,point,trial.axis[arm],trial.normal)
    for arm,q in commands.items():
        check(w.tool_command(arm,q,n=0) and np.allclose(w._tool_q(arm)[0],q,atol=1.e-6,rtol=0.),
              'incomplete support command')
    check(timestamp==w.sim.getSimulationTime(),'asynchronous support step')
    w.steps(1)
    trial.readback(depth_um)
    return dict(step=len(trial.raw)-1,down_um=depth_um,q={arm:q.tolist() for arm,q in commands.items()})


class Excursion(fixture.EntryTrial):
    def readback(self,depth_um):
        check(self.port.safe() and self.port.closed() and not self.port.closures
              and np.allclose(self.port.q(),self.entry,atol=1.e-6,rtol=0.),'parked pose changed')
        for arm in ARMS:
            target = self.target(arm,self.pull)-depth_um*1.e-6*self.normal
            m = CUT.grip.matrix(self.w,arm+'_tcp')
            check(np.linalg.norm(m[:,3]-target)<=1.e-5 and m[:,1]@self.normal>.9999
                  and m[:,2]@self.axis[arm]>.9999,'support position drift')

    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        cfg = plan()
        root = w.args.out.parent
        original = read(root/'start.json')
        nodes,tcp = zip(*self.raw)
        r.update(preload_sha256=parent.joint.digest(nodes,tcp,w.u,w.v,128),plain=w.audit_plain())
        check(len(nodes)==128 and r['preload_sha256']==original['preload'] and w.args.band is None
              and p.ready() and p.safe() and r['plain']['skins']==[1196,144]
              and self.pull==.2 and self.cfg['max_step_mm']>=.0125,'invalid starting conditions')
        rng = np.random.default_rng(cfg['seed'])
        sensor = read(parent.pairs.SPEC)
        data.update(mode='closed_excursion',authorized=False,closures=0,seed=cfg['seed'],commands=[],stops=[])
        with w.truth.purpose('mechanical_cut_planning'):
            sheet = w.nodes()
        center = sheet[0,11:13].mean(0)-.005*w.v
        _,z,x = CUT.aim(sheet,3,w.args.model,w.u,w.v,.10)
        w.on_step = self.watch
        try:
            self.phase('park')
            self.entry = self.solve(center,z,x)
            CUT.Trial.move(self,self.entry)
            self.readback(0)
            previous = 0
            for i,(level,depth) in enumerate(zip(LEVELS,cfg['steps_um'],strict=True)):
                self.phase('entry_'+level)
                if i:
                    for value in ramp(previous,depth,cfg['ticks_per_ramp']):
                        data['commands'].append(paired_step(self,value))
                w.steps(cfg['settle'])
                self.readback(depth)
                self.sample('entry_'+level,True,0)
                check(fixture.capacity()>160.,'insufficient unreserved space')
                key = parent.sensor.capture(self,data,'work',rng,sensor)
                data['stops'].append(dict(step=len(self.raw)-1,down_um=depth,key=key))
                print('captured',i,level,flush=True)
                previous = depth
            check(previous==0 and len(data['commands'])==160,'incomplete excursion')
            self.phase('ready')
            CUT.Trial.move(self,p.ready_q)
            self.final = self.sample('ready',True,0)
            check(p.ready() and p.safe() and p.closed() and not p.closures
                  and np.array_equal(self.initial,self.final),'changed sheet or ready pose')
            data.update(ready=True,closed=True,moves=r['moves'])
        finally:
            w.on_step = None
        self.phase('release')
        self.aperture(self.grip['open_rad'])
        for k,f in enumerate((None,.75,.5,.25,0.)):
            if f is not None:
                self.edges_pose(f)
            if f==0.:
                w.steps(10)
            edges = self.sample('release_'+str(k),False,0)
            check(p.ready() and np.array_equal(edges,self.initial),'damage on release')
        self.phase('complete')


@contextmanager
def layout():
    with patch.multiple(fixture,POSES=LEVELS,KEYS=KEYS):
        yield


def run(args):
    check(args.host=='127.0.0.1' and args.port==PORTS[0] and args.workers==1
          and args.launch_simulator.is_file() and args.out.resolve()==OUT and OUT.resolve()==OUT
          and args.stage_dir.resolve()==STAGE and STAGE.resolve()==STAGE and not OUT.exists()
          and not STAGE.exists() and not any(prior.lane.listening(p) for p in PORTS),'wrong lane or destination')
    start,batch = registration()
    check(fixture.capacity()>384.,'insufficient reserve')
    OUT.mkdir(exist_ok=False)
    STAGE.mkdir(exist_ok=False)
    with (OUT/'registration.json').open('xb') as stream:
        stream.write((prior.VIEWS/'registration.json').read_bytes())
    check(sha(OUT/'registration.json')==start['protocol']['reference'],'wrong base')
    write(OUT/'start.json',start)
    job = pilot.prepare(args,SLOT,batch)
    with patch.object(prior.lane,'dedicated',prior.isolated), \
            patch.object(parent.pairs.plain,'PlainWorld',UNCUT.UncutWorld), \
            patch.object(prior.prior,'Trial',Excursion):
        result = prior.prior.worker(args.port,[job])
    check(result=={SLOT:'completed'},'incomplete excursion')
    with layout():
        sealed = fixture.verify_slot(OUT/SLOT,SLOT)
    check(all(sha(ROOT/k)==v for k,v in start['sources'].items()),'changed capture')
    write(OUT/'finish.json',dict(start=sha(OUT/'start.json'),slots={SLOT:sealed}))
    print('finish',sha(OUT/'finish.json'),flush=True)


if __name__=='__main__':
    run(pilot.parser().parse_args())
