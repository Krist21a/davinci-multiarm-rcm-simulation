"""Closed stationary entry holds at two real no-guide support preparations."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase4_sag_transfer as other
import run_phase4_sag_entry as first
from run_phase4_sag_entry import (DATA,ROOT,PORTS,CUT,UNCUT,ARMS,KEYS,LEVELS,check,fixture,
                                  parent,pilot,prior,read,sha,write)

ID = 'phase4_sag_hold_v1'
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
SPEC = ROOT/'config/task'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
PIN = '5be9ec710af478cba817d31c839e00f1fef684344f910843fe0cb393c3641cc6'
SLOTS = [first.SLOT,other.SLOT]
LIP = HOME.parent/'phase4_lip_sampling_v1'
TIMING = HOME.parent/'phase4_sag_delay_v1'


def plan():
    check(sha(SPEC)==PIN,'changed hold plan')
    return read(SPEC)


def registration():
    spec = plan()
    start,batch = other.registration()
    source = LIP/'estimates/summary.json'
    result = read(source)
    check(sha(source)==spec['spatial'] and result['spatial'] and not result['temporal']
          and result['retrospective'] and not result['online'] and spec['slots']==SLOTS
          and sha(TIMING/'summary.json')==spec['timing'] and spec['range']==start['protocol']['range']
          and spec['reference']==start['protocol']['reference'] and spec['qualification_plan']==sha(fixture.PLAN)
          and [batch['probes'][s]['yaw_deg'] for s in SLOTS]==[3.1,2.9]
          and all(batch['probes'][s]['band'] is None for s in SLOTS),'changed predecessor')
    optical = LIP/'optical/start.json'
    check(sha(optical)==read(LIP/'optical/lock.json')['start']
          and sha(LIP/'optical/lock.json')==result['optical'],'wrong lip reader')
    files = (SPEC,source,optical,Path(__file__),Path(other.__file__),TIMING/'summary.json')
    sources = {**start['sources'],**read(optical)['sources']}
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    references = {s:prior.VIEWS/s/'result.json' for s in SLOTS}
    preloads = {s:read(p)['preload_sha256'] for s,p in references.items()}
    check(len(set(preloads.values()))==2 and all(sha(ROOT/k)==v for k,v in sources.items()),
          'changed sources or duplicated preparation')
    return dict(protocol=spec,keys=KEYS,sources=sources,preloads=preloads,slots=SLOTS,ports=list(PORTS),
                references={s:sha(p) for s,p in references.items()}),batch


def sweep(before,after):
    check((before,after) in [(0,1000),(1000,0)],'unregistered ramp')
    step = 250 if after>before else -250
    return [value for start in range(before,after,step) for value in first.ramp(start,start+step,20)]


class Hold(first.Excursion):
    def handoff(self,data):
        w,p,r = self.w,self.port,self.r
        cfg = plan()
        slot = w.args.challenge
        nodes,tcp = zip(*self.raw)
        r.update(preload_sha256=parent.joint.digest(nodes,tcp,w.u,w.v,128),plain=w.audit_plain())
        check(len(nodes)==128 and r['preload_sha256']==read(OUT/'start.json')['preloads'][slot]
              and w.args.band is None and p.ready() and p.safe() and r['plain']['skins']==[1196,144]
              and self.pull==.2 and self.cfg['max_step_mm']>=.0125,'invalid initial hold')
        seed = cfg['seed_base']+SLOTS.index(slot)
        rng = np.random.default_rng(seed)
        sensor = read(parent.pairs.SPEC)
        data.update(mode='closed_plateaus',authorized=False,closures=0,seed=seed,commands=[],stops=[],holds=[])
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
            for index,value in enumerate(cfg['levels_um']):
                if index:
                    self.phase('sweep_'+str(index))
                    for d in sweep(previous,value):
                        data['commands'].append(first.paired_step(self,d))
                hold = dict(index=index,down_um=value,begin=len(self.raw))
                data['holds'].append(hold)
                tick = 0
                for when in cfg['hold_ticks']:
                    name = 'entry_'+LEVELS[len(data['stops'])]
                    self.phase(name)
                    w.steps(when-tick)
                    tick = when
                    self.readback(value)
                    self.sample(name,True,0)
                    check(fixture.capacity()>160.,'insufficient unreserved space')
                    key = parent.sensor.capture(self,data,'work',rng,sensor)
                    data['stops'].append(dict(step=len(self.raw)-1,down_um=value,tick=tick,key=key,index=index))
                    print('captured',slot,index,tick,key,flush=True)
                self.phase('follow_'+str(index))
                w.steps(cfg['follow_ticks'])
                self.readback(value)
                hold['end'] = len(self.raw)-1
                check(hold['end']-hold['begin']+1==53,'wrong hold duration')
                previous = value
            check(previous==0 and len(data['commands'])==160 and len(data['stops'])==9,'missing progression')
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


def run(args):
    check(args.host=='127.0.0.1' and args.port==PORTS[0] and args.workers==1
          and args.launch_simulator.is_file() and args.out.resolve()==OUT and OUT.resolve()==OUT
          and args.stage_dir.resolve()==STAGE and STAGE.resolve()==STAGE and not OUT.exists()
          and not STAGE.exists() and not any(prior.lane.listening(p) for p in PORTS),'wrong hold lane')
    start,batch = registration()
    check(fixture.capacity()>512.,'insufficient extra space')
    OUT.mkdir(exist_ok=False)
    STAGE.mkdir(exist_ok=False)
    with (OUT/'registration.json').open('xb') as stream:
        stream.write((prior.VIEWS/'registration.json').read_bytes())
    check(sha(OUT/'registration.json')==plan()['reference'],'wrong reference')
    write(OUT/'start.json',start)
    results = {}
    for slot in SLOTS:
        check(fixture.capacity()>320. and all(sha(ROOT/k)==v for k,v in start['sources'].items()),
              'insufficient space or changed study')
        job = pilot.prepare(args,slot,batch)
        with patch.object(prior.lane,'dedicated',prior.isolated), \
                patch.object(parent.pairs.plain,'PlainWorld',UNCUT.UncutWorld), \
                patch.object(prior.prior,'Trial',Hold):
            result = prior.prior.worker(args.port,[job])
        check(result=={slot:'completed'},'failed hold')
        with first.layout():
            results[slot] = fixture.verify_slot(OUT/slot,slot)
        check(results[slot]['preload']==start['preloads'][slot],'wrong preparation')
        print('verified',slot,flush=True)
    check(all(sha(ROOT/k)==v for k,v in start['sources'].items()),'changed fixture')
    write(OUT/'finish.json',dict(start=sha(OUT/'start.json'),slots=results))
    print('finish',sha(OUT/'finish.json'),flush=True)


if __name__=='__main__':
    run(pilot.parser().parse_args())
