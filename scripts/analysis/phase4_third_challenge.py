"""Screen prescribed motion challenges on native dynamics after the third verified bite."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_pull_cadence as previous
from phase4_pull_cadence import lab,HOME,ROOT,DATA,ARMS,STATIONS,read,sha,emit,check,spans

ID = 'phase4_third_challenge_v1'
OUT = DATA/ID
DEPTH = 'd7ba618483491d30c8f3ad175e0d6006f12b6be4453cc748ed10b3be1f44e1fd'
CADENCE = '00365d0334945e8adc01b2ba06c23732fcf86e3baaee7d56c6ac7b283d9e8e2f'
GROUPS = {'phase4_visual_resume_v16':('resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818'),
          'phase4_relax_exchange_v1':('recovery',previous.previous.PINS['phase4_relax_exchange_v1'])}
DIRECTIONS = {'hold':[0,0],'left_in':[1,0],'right_in':[0,-1],'both_in':[1,-1],
              'left_out':[-1,0],'right_out':[0,1],'both_out':[-1,1]}
N = 12


def adapter():
    code = lab.LUA.read_text(encoding='utf8')
    for old,new in (('a<24*5','a<24*7'),('assert(count==10)','assert(count==14)')):
        check(code.count(old)==1,'different topology loader')
        code = code.replace(old,new)
    return code


def plan():
    p = HOME/'phase4_inner_surface_v1'
    records = read(p/'scores.json')
    check(sha(p/'summary.json')==DEPTH and read(p/'summary.json')['scores']==sha(p/'scores.json')
          and not read(p/'summary.json')['sections']['third']['classes']['overstretch_veto']
          and sha(HOME/previous.ID/'summary.json')==CADENCE
          and read(HOME/previous.ID/'start.json')==previous.plan(),'changed mechanical baseline')
    cases = {}
    for name,(stage,pin) in GROUPS.items():
        parent = HOME/name/stage
        s = read(parent/'summary.json')
        check(sha(parent/'summary.json')==pin and s['scores']==sha(parent/'scores.json')
              and s['physical']==sha(parent.parent/'lock.json'),'unsealed challenge')
        for k,r in read(parent/'scores.json').items():
            if not r['verified']:
                continue
            ticks = {v['key']:v['tick'] for v in records[name][k]['frames']}
            check(r['released'] and ticks['fourth_near']-ticks['third_park']>N,'incomplete original')
            cases[name+'/'+k] = ticks['third_park']
    check(len(cases)==5,'different controls')
    return dict(id=ID,parents=[DEPTH,CADENCE],cases=cases,directions=DIRECTIONS,steps=N,
        inputs={**previous.plan()['sources'],Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},
        adapter=sha256(adapter().encode()).hexdigest(),
        design='Isolated mechanics only. Take every independently verified finish from V16 and the '
               'exchange series. Start at the measured third park. First reproduce 12 stationary '
               'jaw ticks before fourth near, including contact sets, retained points, drift and '
               'node positions to 1e-6 mm. Only then prescribe left, right or bilateral translation '
               'towards or away from centre by 0.15 mm per moving grasper. Six equal microsteps, '
               'two ticks per microstep. Do not change friction or solve settings. Stop on any '
               'contact, slip or tear alarm. Record all same-time three span classes vs loaded '
               'material at tick 144, counts, alarm, peak slip, repeated initial states and direction. '
               'For future image calibration require all five prefixes without alarm, at least '
               'two deep contacts and three continuous nodes per side, all held left gauges normal '
               'and all five final left gauges matching the intended challenge, with no opposite '
               'decision on the other two gauges. No generated image, controller, IK, actuation '
               'or qualification. The labels only describe potential calibration cases.')


def stimulus(start,u,mode):
    check(start.shape==(2,3,4) and abs(np.linalg.norm(u)-1.)<1.e-7 and
          (start[1,:,3]-start[0,:,3])@u>0. and mode in DIRECTIONS,'invalid transverse fixture')
    poses = np.repeat(start[None],N,axis=0)
    ds = np.repeat(np.arange(1,7),2)*.000025
    poses[:,:,:,3] += ds[:,None,None]*np.outer(DIRECTIONS[mode],u)
    return poses

class ThirdPark(lab.Replay):
    def __init__(self,key,runtime,tick):
        self.runtime = runtime
        name,slot = key.split('/')
        pins = read(HOME/name/'lock.json')
        def verified(file):
            path = DATA/key/file
            check(sha(path)==pins[slot+'/'+file],'unbound snapshot')
            return path
        self.record = r = read(verified('result.json'))
        with np.load(verified('support.npz'),allow_pickle=False) as z:
            self.x,self.tcp,self.u,self.v = (z[k] for k in ('nodes','tcp','u','v'))
        idx = self.idx = tick-1
        cp = r['checkpoints']['visual_third_park']
        grip,sample = r['effective_grip'],r['monitor'][idx]
        edges = cp['edges']
        check(cp['t']==sample['time_s'] and cp['closures']==sample['closures']==3
              and edges['prefix_rows']==edges['farthest_partial_row_end']==7
              and edges['newly_dead_edges']==14 and not cp['stats']['torn']
              and len(self.x)==len(self.tcp)==len(r['monitor']) and grip['friction']==.65
              and grip['layer_m']==.000575 and all(sample['health'][a]['state']=='stable' for a in ARMS),
              'wrong initial support')
        self.start = self.tcp[idx]
        check(np.array_equal(self.tcp[tick:tick+N],stimulus(self.start,self.u,'hold')),'moving grasper')
        self.refs = {}
        self.kept = {}
        mesh = []
        for j,arm in enumerate(ARMS):
            self.refs[arm] = {c['node']:c['local_xyz'] for c in r['checkpoints']['closed']['contacts'][arm]}
            self.kept[arm] = set(sample['health'][arm]['retained'])
            with np.load(verified(arm+'_visual_third_park.npz'),allow_pickle=False) as z:
                pose = z['tcp']
                check(np.max(abs(pose-self.start[j]))<1.e-7,'changed jaw pose')
                for face in ('yaw_ref1_respondable_visual','yaw_ref2_respondable_visual'):
                    local = (z[face]-pose[:,3])@pose[:,:3]
                    mesh.append([local.ravel().tolist(),z[face+'_faces'].ravel().tolist()])
        state = dict(jaw=[grip['arms'][a]['close_rad'] for a in ARMS],mu=grip['friction'],
            layer=grip['layer_m'],mesh=mesh,start=self.start.reshape(2,12).tolist(),
            contacts=[sample['contacts'][a] for a in ARMS],sheet=r['plain']['sheet'],
            x=self.x[idx].reshape(-1,3).tolist(),previous=self.x[idx-1].reshape(-1,3).tolist())
        self.code = lab.native()+'\nlocal S='+lab.simtools.lua(state)+'\n'
        self.origin = sha256(self.x[idx-1:idx+1].tobytes()+self.start.tobytes()).hexdigest()


def simulate(world,mode):
    timeline = []
    poses = stimulus(world.start,world.u,mode)
    deviation = 0.
    # Only the snapshot topology is different. Keep the native step and contact checks.
    code = adapter()
    with patch.object(lab,'LUA') as source:
        source.read_text.return_value = code
        for item,xyz in world.simulate(poses):
            if mode=='hold':
                i = world.idx+item['step']
                expected = world.record['monitor'][i]
                deviation = max(deviation,float(1000.*np.linalg.norm(xyz-world.x[i],axis=2).max()))
                for a in ARMS:
                    check(expected['closures']==3 and sorted(item[a]['active'])==
                          sorted(x['node'] for x in expected['contacts'][a]) and
                          item[a]['retained']==sorted(expected['health'][a]['retained']) and
                          abs(item[a]['drift_mm']-expected['health'][a]['drift_mm'])<1.e-6,
                          'unmatched control contacts')
            timeline.append(dict(item,spans=spans(world.x[143],xyz)))
    if mode=='hold':
        check(deviation<1.e-6 and len(timeline)==N and not timeline[-1]['alarms'],'unmatched control')
    return dict(trace=timeline,maximum_error_mm=deviation if mode=='hold' else None)


def lock():
    return {k:sha(OUT/(k+'.json')) for k in ('start','traces')}


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'traces.json').exists(),'different plan')
    runtime = lab.LuaRuntime()
    worlds,records = {},{}
    for key,tick in spec['cases'].items():
        w = worlds[key] = ThirdPark(key,runtime,tick)
        hold = simulate(w,'hold')
        records[key] = dict(origin=w.origin,initial=spans(w.x[143],w.x[w.idx]),profiles=dict(hold=hold))
        print(key,hold['maximum_error_mm'],flush=True)
    for mode in list(DIRECTIONS)[1:]:
        for key,w in worlds.items():
            records[key]['profiles'][mode] = simulate(w,mode)
        print(mode,flush=True)
    check(spec==plan(),'changed experiment')
    emit(OUT/'traces.json',records)
    emit(OUT/'lock.json',lock())
    print('seal',sha(OUT/'lock.json'),flush=True)


def label(mode):
    if mode=='hold':
        return 'in_band'
    return 'would_pull' if mode.endswith('_in') else 'overstretch_veto'


def validate(values):
    check(list(values)==list(STATIONS),'missing station')
    for m in values.values():
        e = m['mm']
        check(np.isfinite([e,m['mad']]).all() and m['mad']>=0. and
              m['action']==('dispersion' if m['mad']>.15 else 'would_pull' if e>.12 else
                            'overstretch_veto' if e<-.12 else 'in_band'),'different gauge')


def measure(raw,mode):
    trace = raw['trace']
    check(0<len(trace)<=N and (len(trace)==N or trace[-1]['alarms']),'truncated motion')
    if mode=='hold':
        check(len(trace)==N and not trace[-1]['alarms'] and 0<=raw['maximum_error_mm']<1.e-6,
              'unverified baseline')
    for i,row in enumerate(trace):
        validate(row['spans'])
        check(row['step']==i+1 and (not row['alarms'] or i+1==len(trace)) and
              (row['alarms'] or (not row['torn'] and all(row[a]['deep']>=2 and
              len(row[a]['retained'])>=3 and row[a]['drift_mm']<.15 for a in ARMS))),
              'unreported stop')
    return dict(steps=len(trace),alarms=trace[-1]['alarms'],maximum_error_mm=raw['maximum_error_mm'],
        min_deep=[min(t[a]['deep'] for t in trace) for a in ARMS],
        min_kept=[min(len(t[a]['retained']) for t in trace) for a in ARMS],
        max_drift_mm=[max(t[a]['drift_mm'] for t in trace) for a in ARMS],
        spans=trace[-1]['spans'],series=[t['spans'] for t in trace])


def summarize(rows,spec):
    check(list(rows)==list(spec['cases']) and spec['directions']==DIRECTIONS,'different cases')
    for v in rows.values():
        check(list(v['profiles'])==list(DIRECTIONS) and len(v['origin'])==64,'missing contrast')
        validate(v['initial'])
        for mode,t in v['profiles'].items():
            check(0<t['steps']==len(t['series'])<=N and t['series'][-1]==t['spans']
                  and (t['alarms'] or (t['steps']==N and min(t['min_deep'])>=2
                  and min(t['min_kept'])>=3 and max(t['max_drift_mm'])<.15)),'incomplete result')
            for m in t['series']:
                validate(m)
            if mode=='hold':
                check(t['maximum_error_mm']<1.e-6 and not t['alarms'],'unverified original')
    stats = {}
    for mode in DIRECTIONS:
        goal = label(mode)
        valid = [v['profiles'][mode] for v in rows.values() if not v['profiles'][mode]['alarms']]
        matched = {s:sum(t['spans'][s]['action']==goal for t in valid) for s in STATIONS}
        contrary = sum(any(t['spans'][s]['action'] not in (goal,'in_band')
                           for s in ('right','full')) for t in valid)
        stats[mode] = dict(complete=len(valid),matched=matched,contrary=contrary)
    eligible = [k for k,v in stats.items() if k!='hold' and not v['contrary'] and
                v['complete']==v['matched']['left']==stats['hold']['matched']['left']==len(rows)]
    return dict(origins=len({v['origin'] for v in rows.values()}),comparisons=len(rows)*len(stats),
        profiles=stats,eligible=eligible,authority=False,new_trials=0,qualification=False)


def score(pin):
    spec = plan()
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock() and read(OUT/'start.json')==spec
          and not (OUT/'scores.json').exists(),'different replay')
    traces = read(OUT/'traces.json')
    rows = {k:dict(origin=r['origin'],initial=r['initial'],profiles={m:measure(v,m)
            for m,v in r['profiles'].items()}) for k,r in traces.items()}
    report = summarize(rows,spec)
    check(read(OUT/'lock.json')==lock() and plan()==spec,'changed traces')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--start']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected replay seal')
        score(sys.argv[2])
