"""Isolated, paired contact replay at equal net excursion. No live or visual access."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_contact_checkpoint as lab
from phase4_contact_checkpoint import ROOT,HOME,DATA,ARMS,INDEX,read,sha,emit,check

ID = 'phase4_outward_contact_v2'
OUT = DATA/ID
PARENT = 'phase4_bank_stress_v1'
PIN = 'f79cd812f56f1843ed9398c0cc29c16eed01210aa72e8a8dc4896edcc1a75921'
SLOTS = ['probe_'+str(j)+'_0' for j in range(4)]
MODES = ('stationary','left_original','left_pulse','left_even',
         'right_original','right_pulse','right_even',
         'left_first','right_first','together','together_even')
WATCH = 195  # Identified by the independent audit of the rejected trial, zero-based.


def travel(mode):
    """Outward mm from the closed park. One settle, twelve movements, four final holds."""
    check(mode in MODES,'unknown schedule')
    d = np.zeros((17,2),int)  # units of 12.5 micrometres
    for side,name in enumerate(('left','right')):
        if mode==name+'_original':
            d[1:7:2,side] = 4
        elif mode in (name+'_pulse','together'):
            d[1:13:4,side] = 4
        elif mode in (name+'_even','together_even'):
            d[1:13,side] = 1
        elif mode.endswith('_first'):
            d[1 if mode==name+'_first' else 3:13:4,side] = 4
    check(np.all(d>=0) and d.max()<=4 and set(d.sum(0))<={0,12},'unexpected travel')
    return np.cumsum(d,axis=0)/80.


def plan():
    q = HOME/PARENT/'field'
    report = read(q/'summary.json')
    check(sha(q/'summary.json')==PIN and report['scores']==sha(q/'scores.json')
          and report['physical']==sha(q.parent/'lock.json'),'unbound source')
    paths = [Path(__file__),Path(lab.__file__),lab.LUA,Path(lab.policy.__file__),
             Path(lab.policy.geometry.__file__),Path(lab.simtools.__file__),Path(lab.specimen.__file__),
             ROOT/'scripts/tests/test_lua_safety.py',lab.specimen.TISSUE/'tissue.lua',
             lab.specimen.TISSUE/'bilateral_contact_v1.lua',q/'summary.json',q.parent/'lock.json']
    return dict(id=ID,stage=lab.PHYSICS,slots=SLOTS,watched=WATCH,modes=list(MODES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Retrospective after observed left deep-contact loss. Reconstruct four stopped or '
            'completed mechanical tracks from tick 353, retaining duplicates. Require <1e-6 mm '
            'node and median drift error, exact active, originally retained and deep counts, and '
            'the same stop. Examine node 195 before admission, within projections and at report, '
            'with an isolated read-only trace that must reproduce the unmodified native transcript '
            'byte for byte. Compare stationary, single arm (original, pulse, even per arm), and bilateral '
            '(left first, right first, synchronous pulse, synchronous even). Per participating '
            'arm 0.15 mm outward over 12 ticks, then four holds. A single arm advances 0.05 mm '
            'every second or fourth tick or 0.0125 every tick. Match only within equal end-position groups. '
            'Report first contact alarm and observed step, including last failed state. No live '
            'motion. No approvals. No controller or optics, no release, no inverse kinematics '
            'or strain/visual permission. No changes to solver, contacts, thresholds or layer.')


def instrument(world,poses):
    # Trace the original mesh queries without changing their return values or feeding back a result.
    original = world.code+'local poses='+lab.simtools.lua(poses.reshape(-1,2,12).tolist())+'\n'
    script = lab.LUA.read_text(encoding='utf8')
    src = original
    log = """
    local function observeFace(g,k,p,stage)
        if k~=WATCHED or g~=grips[1] then return end
        local hi,lo=height(g.top,p,1),height(g.bottom,p,-1)
        local status='compressed'
        if not hi or not lo then status='outside_projection'
        elseif not (lo<p[2] and p[2]<hi) then status='outside_gap'
        elseif hi-lo>=g.h then status='gap_open' end
        diagnostics[#diagnostics+1]=table.concat({stage,status},' ')
    end
"""
    for marker,addition in [('local function span(g,p)',log),
            ('if lo and (g.admitted[k]',"observeFace(g,k,p,'admission') "),
            ('if not lo then g.admitted[k]',"observeFace(g,k,p,'projection') "),
            ('if lo and p[2]-lo', "observeFace(g,k,p,'report') ")]:
        check(src.count(marker)==1,'unmatched hook')
        src = src.replace(marker,addition+marker)
    src = 'local WATCHED,diagnostics='+str(WATCH+1)+',{}\n'+src
    marker = 'return table.concat(out,'
    check(script.count(marker)==1,'no trace sink')
    # The checkpoint loader also calls contactBegin once, before the first simulated step.
    check(script.count('local out={}')==1,'unrecognized setup')
    tail = script.replace('local out={}',"assert(#diagnostics==1) diagnostics={} local out={}")
    tail = tail.replace(marker,'for _,msg in ipairs(diagnostics) do out[#out+1]=msg end\n'+marker)
    lines = lab.execute(world.runtime,src+tail)
    check(lines[:len(poses)]==lab.execute(world.runtime,original+script),'observation changed physics')
    events = []
    for line in lines[len(poses):]:
        stage,status = line.split()
        if stage=='admission':
            events.append([])
        events[-1].append([stage,status])
    check(len(events)==len(poses),'missing admission')
    return events


def evaluate(world,poses,reference=None):
    rows = []
    worst = 0.
    for sample,xyz in world.simulate(poses):
        i = INDEX+sample['step']
        if reference is not None:
            obs = world.record['monitor'][i]
            actual = reference[sample['step']-1]
            worst = max(worst,1000.*float(np.linalg.norm(xyz-world.x[i],axis=2).max()))
            for arm in ARMS:
                h = sample[arm]
                check(sorted(h['active'])==sorted(c['node'] for c in obs['contacts'][arm])
                      and sorted(obs['health'][arm]['retained'])==h['retained']
                      and abs(h['drift_mm']-obs['health'][arm]['drift_mm'])<1.e-6
                      and h['deep']==len(actual[arm]['deep']),'mismatched contact')
        rows.append(sample)
    n = len(rows)
    if reference is not None:
        check(n==len(reference)==len(poses) and worst<1.e-6
              and bool(rows[-1]['alarms'])==(not reference[-1]['tracked']),'incorrect replay')
    events = instrument(world,poses[:n])
    for row,steps in zip(rows,events,strict=True):
        row['face'] = steps
    return dict(trace=rows,max_node_mm=worst if reference is not None else None)


def lock(p):
    return {k:sha(p/(k+'.json')) for k in ('start','traces')}


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    runtime = lab.LuaRuntime()
    source = read(HOME/PARENT/'field/scores.json')
    records = {}
    worlds = {}
    for name in SLOTS:
        world = worlds[name] = lab.Replay(PARENT+'/'+name,runtime)
        proof = evaluate(world,world.tcp[INDEX+1:],source[name]['field']['deep_trace'])
        history = sha256(world.x[INDEX-1:INDEX+1].tobytes()+world.start.tobytes()).hexdigest()
        records[name] = dict(history=history,proof=proof,profiles={})
        print(name,len(proof['trace']),proof['max_node_mm'],flush=True)
    for mode in MODES:
        grid = travel(mode)
        for name,world in worlds.items():
            poses = np.repeat(world.start[None],len(grid),axis=0)
            poses[:,:,:,3] += grid[:,:,None]*.001*np.array([-1.,1.])[None,:,None]*world.u
            records[name]['profiles'][mode] = evaluate(world,poses)['trace']
        print(mode,flush=True)
    check(plan()==spec,'changed replay')
    emit(OUT/'traces.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def measure(rows):
    check(rows and all(x['step']==i+1 and (not x['alarms'] or i==len(rows)-1)
                       for i,x in enumerate(rows)),'motion beyond stop')
    end = rows[-1]
    active = [WATCH in x[ARMS[0]]['active'] for x in rows]
    failures = []
    for item,seen in zip(rows,active,strict=True):
        face = item['face']
        check(face and face[0][0]=='admission' and sum(a=='admission' for a,b in face)==1
              and all(a in ('admission','projection','report')
                      and b in ('compressed','gap_open','outside_projection','outside_gap')
                      for a,b in face),'invalid audit event')
        if not seen:
            failures.append(dict(step=item['step'],query=face[-1],calls=len(face)))
    return dict(n=len(rows),alarms=end['alarms'],deep=[end[a]['deep'] for a in ARMS],
                drift_mm=[end[a]['drift_mm'] for a in ARMS],
                retained=[len(end[a]['retained']) for a in ARMS],
                first_missing=failures[0] if failures else None)


def summarize(scores):
    check(list(scores)==SLOTS,'wrong cases')
    source = read(HOME/PARENT/'field/scores.json')
    modes = {}
    def audit(item,n):
        alarms = item['alarms']
        check(1<=item['n']<=n and (item['n']==n or alarms),'missing step')
        if 'invalid_support' not in alarms:
            for i,arm in enumerate(ARMS):
                check((arm+':weak' in alarms)==(item['deep'][i]<2 or item['retained'][i]<3)
                      and (arm+':slip' in alarms)==(item['drift_mm'][i]>=.15),'wrong alarm')
        fault = item['first_missing']
        if fault:
            check(1<=fault['step']<=item['n'] and fault['calls']>0,'wrong loss tick')
    for name,case in scores.items():
        proof = case['proof']
        events = source[name]['field']['deep_trace']
        expected = next((x['tick']-353 for x in events if str(WATCH) not in x['psm1']['depths']),None)
        audit(proof,len(events))
        check(list(case['profiles'])==list(MODES) and case['max_node_mm']<1.e-6
              and proof['n']==len(events) and bool(proof['alarms'])==(not events[-1]['tracked'])
              and (proof['first_missing'] or {}).get('step')==expected,'unverified reproduction')
    for mode in MODES:
        grid = travel(mode)
        rows = [v['profiles'][mode] for v in scores.values()]
        for item in rows:
            audit(item,len(grid))
        modes[mode] = dict(complete=sum(not x['alarms'] for x in rows),
            step=[x['n'] for x in rows],failed=[x['alarms'] for x in rows],
            excursion_mm=[grid[x['n']-1].tolist() for x in rows],
            missing=[x['first_missing'] for x in rows])
    return dict(cases=len(scores),distinct=len({x['history'] for x in scores.values()}),
        reproduced=sum(x['proof']['n'] for x in scores.values()),
        worst_mm=max(x['max_node_mm'] for x in scores.values()),
        comparisons=len(scores)*len(MODES),profiles=modes,
        authority=False,qualification=False,new_trajectories=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'unsealed input')
    data = read(OUT/'traces.json')
    rows = {k:dict(history=v['history'],proof=measure(v['proof']['trace']),
            max_node_mm=v['proof']['max_node_mm'],
            profiles={m:measure(z) for m,z in v['profiles'].items()}) for k,v in data.items()}
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected recorded run')
        score(sys.argv[2])
