"""Reconstruct the entire two-jaw load from the closed sheet. Offline dynamics only."""
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

import phase4_arm_lead as prior
from phase4_arm_lead import ARMS,ROOT,HOME,DATA,read,sha,check,emit,lab

ID = 'phase4_closed_history_v1'
OUT = DATA/ID
CASES = prior.KEYS+['phase4_left_preload_v2/probe_'+str(i)+'_0' for i in range(4)]
TEMPLATE = lab.LUA


def adapter():
    src = TEMPLATE.read_text(encoding='utf8')
    begin = src.index('local count=0')
    end = src.index('assert(count==10)')+len('assert(count==10)')
    remove = src[begin:end].replace('a<24*5','a>=24*first and a<24*stop')
    remove = remove.replace('assert(count==10)','assert(count==2*(stop-first))')
    events = ('    if i==196 or i==300 then\n'
              '        local first,stop=0,3\n'
              '        if i==300 then first,stop=3,5 end\n'
              +remove+'\n    end\n    tissueStep()')
    return lab.specimen.replace(src[:begin]+src[end:],'    tissueStep()',events)


class ClosedReplay(lab.Replay):
    def __init__(self,key,runtime):
        check(key in CASES,'unknown load')
        self.runtime = runtime
        name,slot = key.split('/')
        pins = read(HOME/name/'lock.json')
        def verified(file):
            path = DATA/key/file
            check(sha(path)==pins[slot+'/'+file],'changed load input')
            return path
        self.record = r = read(verified('result.json'))
        with np.load(verified('support.npz'),allow_pickle=False) as z:
            self.x,self.tcp,self.u,self.v = (z[k] for k in ('nodes','tcp','u','v'))
        with np.load(verified('setup.npz'),allow_pickle=False) as z:
            self.closed,self.before,self.start = z['nodes'][-1],z['nodes'][-2],z['tcp'][-1]
        self.n = 353 if key in prior.KEYS else 128
        grip = r['effective_grip']
        check(len(self.x)==len(self.tcp)==len(r['monitor'])>=self.n and grip['friction']==.65
              and grip['layer_m']==.000575 and r['pull_m']==.0002 and
              np.all(self.tcp[7:self.n]==self.tcp[7]),'different preload')
        if self.n==353:
            sample = r['checkpoints']['visual_second_park']
            check(sample['edges']['prefix_rows']==5 and sample['edges']['newly_dead_edges']==10
                  and sample['closures']==2,'unexpected event')
        contacts = r['checkpoints']['closed']['contacts']
        self.refs = {a:{c['node']:c['local_xyz'] for c in contacts[a]} for a in ARMS}
        self.kept = {a:set(ref) for a,ref in self.refs.items()}
        mesh = []
        for j,arm in enumerate(ARMS):
            with np.load(verified(arm+'_closed.npz'),allow_pickle=False) as z:
                pose = z['tcp']
                check(np.array_equal(self.closed.reshape(-1,3),z['nodes'])
                      and np.max(abs(pose-self.start[j]))<1.e-7,'different closed pose')
                for face in ('yaw_ref1_respondable_visual','yaw_ref2_respondable_visual'):
                    local = (z[face]-pose[:,3])@pose[:,:3]
                    mesh.append([local.ravel().tolist(),z[face+'_faces'].ravel().tolist()])
        state = dict(jaw=[grip['arms'][a]['close_rad'] for a in ARMS],mu=grip['friction'],
                     layer=grip['layer_m'],mesh=mesh,start=self.start.reshape(2,12).tolist(),
                     contacts=[contacts[a] for a in ARMS],sheet=r['plain']['sheet'],
                     x=self.closed.reshape(-1,3).tolist(),previous=self.before.reshape(-1,3).tolist())
        self.code = lab.native()+'\nlocal S='+lab.simtools.lua(state)+'\n'

    def simulate(self,poses):
        # Use a private copy of the adapter. Leave the original snapshot reader unchanged.
        script = adapter()
        class ReplayScript:
            @staticmethod
            def read_text(encoding):
                return script
        call = lab.Replay.simulate
        replay = FunctionType(call.__code__,dict(call.__globals__,LUA=ReplayScript),call.__name__)
        yield from replay(self,poses)


def plan():
    files = [Path(__file__),Path(prior.__file__),HOME/'phase4_left_preload_v2/lock.json']
    return dict(id=ID,cases=CASES,sources={**prior.plan()['sources'],
                **{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        physics=lab.PHYSICS,events=[[196,0,3],[300,3,5]],
        design='Rebuild from the last two closed positions and the original jaws. Compare the '
               'recorded poses of the five prior first-two-bite trials through tick 353 and the '
               'four left preload trials through tick 128. Replay known central severances at ticks '
               '196 and 300 only where recorded. Require all 2277 steps, no alarm, identical active '
               'and continuously retained IDs, node positions, median slips and load transfer within '
               '1e-6 mm before evaluating any alternative load. Preserve all original points. '
               'Repeated setups do not count as independent. Offline dynamics only. No visual '
               'input, new cut, simulation command, changed solver, control or qualification.')


def lock(out):
    return {k:sha(out/(k+'.json')) for k in ('start','predictions')}


def predict():
    start = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    runtime = lab.LuaRuntime()
    records = {}
    for name in CASES:
        world = ClosedReplay(name,runtime)
        rows = records[name] = []
        for r,xyz in world.simulate(world.tcp[:world.n]):
            rows.append(dict(r,nodes=xyz.tolist()))
        print(name,len(rows),flush=True)
    check(start==plan(),'changed dynamics')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(world,rows):
    first = None
    worst = delta = transfer = 0.
    matched = 0
    check(0<len(rows)<=world.n,'missing load trace')
    for i,item in enumerate(rows):
        check(item['step']==i+1,'wrong load step')
        actual = world.record['monitor'][i]
        xyz = np.asarray(item['nodes'])
        err = float(np.linalg.norm(xyz-world.x[i],axis=-1).max()*1000.)
        worst = max(worst,err)
        for a,sign in zip(ARMS,(-1.,1.),strict=True):
            v = item[a]
            health = actual['health'][a]
            slip = abs(v['drift_mm']-health['drift_mm'])
            delta = max(delta,slip)
            ids = v['retained']
            same = (sorted(v['active'])==sorted(c['node'] for c in actual['contacts'][a])
                    and ids==sorted(health['retained']))
            matched += int(same)
            if i==127 and ids:
                moved = ((xyz-world.closed).reshape(-1,3)[ids]@world.u)*sign*1000.
                transfer = max(transfer,abs(float(np.median(moved))-world.record['transport_mm'][a]))
            if not first and (err>=1.e-6 or not same or slip>=1.e-6 or item['alarms']):
                first = dict(step=i+1,arm=a,node_mm=err,drift_mm=slip,ids=same,alarms=item['alarms'])
    return dict(steps=len(rows),first=first,matched=matched,node_mm=worst,slip_mm=delta,
                transfer_mm=transfer,alarms=rows[-1]['alarms'])


def summarize(rows):
    check(list(rows)==CASES,'missing case')
    passed = all(r['steps']==(353 if name in prior.KEYS else 128) and not r['first'] and
                 not r['alarms'] and r['matched']==2*r['steps'] and
                 all(0<=r[k]<1.e-6 for k in ('node_mm','slip_mm','transfer_mm'))
                 for name,r in rows.items())
    return dict(passed=passed,cases=len(rows),steps=sum(v['steps'] for v in rows.values()),
                matched=sum(v['matched'] for v in rows.values()),
                worst_mm=max(v['node_mm'] for v in rows.values()),
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and
          read(OUT/'start.json')==plan(),'unsealed reconstruction')
    rows = {k:grade(ClosedReplay(k,None),r) for k,r in read(OUT/'predictions.json').items()}
    info = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(info,lock=pin,scores=sha(OUT/'scores.json')))
    print(info,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected trace seal')
        score(sys.argv[2])
