"""Retain part of the last pull instead of spending new motion after a refused third return.

Physics-only counterfactual. Use the native cutter on the evolved mesh, never force
the outcome or replace the safety decisions of an interrupted trajectory.
"""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_return_response as previous
import phase4_post_partition as source
from phase4_return_response import HOME,ROOT,DATA,sha,read,check,emit,lock,lab,material,run

ID = 'phase4_return_reserve_v1'
OUT = DATA/ID
PIN = '7c6eb39af2bff2d6ad2bc2befb593f3804a805c059d2d08050e77d1576780e6d'
START = 464
ARRIVAL = 534
AFTER = 587
BEFORE = (483,484,499,500,515,516,519,534)
PROFILES = {'original':[0,0],**{s+'_'+str(um):[um*f,um*(1.-f)]
            for um in (50,100,200) for s,f in (('left',1.),('equal',.5),('right',0.))}}
SHUTTER = r"""
    if cutter and i==cutter.step then
        local saved = sim.getObjectMatrix
        sim.getObjectPosition=function(h) return cutter.positions[h] end
        sim.getObjectMatrix=function(h)
            local a=cutter.axes[h-1]
            return {0,0,a[1],0,0,0,a[2],0,0,0,a[3],0}
        end
        arms[3]={arm='psm2',tcp=1,grip={2,3}}
        local n=tissueCut(3,.5,0)
        arms[3]=nil
        sim.getObjectMatrix=saved
        sim.getObjectPosition=nil
        damage={n}
        for _,s in ipairs(T.springs) do
            if not s.alive then
                damage[#damage+1]=math.min(s.a,s.b)-1
                damage[#damage+1]=math.max(s.a,s.b)-1
            end
        end
    end
"""


def adapter():
    text = lab.LUA.read_text(encoding='utf8')
    for key,new in (('local out={}','local damage,out={-1},{}'),
                    ('    tissueStep()',SHUTTER+'    tissueStep()'),
                    ("return table.concat(out,","table.insert(out,1,table.concat(damage,' '))\nreturn table.concat(out,")):
        check(text.count(key)==1,'changed snapshot loader')
        text = text.replace(key,new)
    return text


def blade(w,n,model):
    if len(w.x)==483:
        return 'local cutter=nil\n'
    d = read(source.dual.evidence(run.OUT/n,read(run.OUT/'lock.json'),'run.json'))
    shot = d['third_arrival']
    event = w.record['tissue']['cut_events'][-1]
    check(len(w.x)==AFTER and shot['steps']==ARRIVAL and shot['stamp']==event['t']
          and event['from_angle']==.5 and event['to_angle']==0 and event['constraints']==4
          and shot['q']==d['cycles']['2']['actions'][4]['before']['psm2']['q']
          and w.record['monitor'][ARRIVAL-1]['closures']==2
          and w.record['monitor'][ARRIVAL]['closures']==3,'unverified cutter time')
    pose = model.pose(np.array(shot['q']))
    tip = pose[:,3]
    pairs = [(pose[:,:3]@p+tip,pose[:,:3]@a) for p,a in model.blade_local()]
    data = dict(step=ARRIVAL-lab.INDEX,positions=[tip.tolist(),*[p.tolist() for p,a in pairs]],
                axes=[a.tolist() for p,a in pairs])
    return 'local cutter='+lab.simtools.lua(data)+'\n'


def trajectory(tcp,u,profile):
    check(profile in PROFILES and len(tcp) in (483,AFTER) and np.shape(u)==(3,)
          and abs(u@u-1.)<1.e-6 and np.array_equal(tcp[464:482:2],tcp[465:482:2])
          and (tcp[481:]==tcp[481]).all(),'wrong support path')
    out = tcp.copy()
    if profile!='original':
        fraction = np.repeat(np.arange(1,10)/9.,2)
        amount = np.array(PROFILES[profile])*1.e-6
        offset = np.outer(amount*[1.,-1.],u)
        out[464:482,:,:,3] += fraction[:,None,None]*offset
        out[482:,:,:,3] += offset
    move = 1000.*((out[464:482:2,:,:,3]-tcp[463,:,:,3])@u)*[-1.,1.]
    check((np.diff(move,axis=0)>0.).all() and (np.diff(move,axis=0)<.05).all()
          and (abs(move[-1]-(.3-np.array(PROFILES[profile])*.001))<=.01).all()
          and np.array_equal(out[:START],tcp[:START]) and np.array_equal(out[:,:,:,:3],tcp[:,:,:,:3]),
          'motion or budget changed')
    return out[353:]


def simulate(w,profile):
    trace,damage = [],[]
    path = trajectory(w.tcp,w.u,profile)
    raw = lab.execute
    code = adapter()
    def execute(runtime,script):
        header,*rows = raw(runtime,script)
        damage.extend(map(int,header.split()))
        return rows
    err = 0.
    with patch.object(lab,'LUA') as adapter_file, patch.object(lab,'execute',execute):
        adapter_file.read_text.return_value = code
        for item,x in w.simulate(path):
            t = item['step']+353
            delta = 1000.*(x-w.x[t-1])
            if t<=START or profile=='original':
                sample = w.record['monitor'][t-1]
                err = max(err,float(np.linalg.norm(delta,axis=2).max()))
                check(err<1.e-6 and not item['alarms'] and all(
                    sorted(item[a]['active'])==sorted(c['node'] for c in sample['contacts'][a])
                    and item[a]['retained']==sorted(sample['health'][a]['retained'])
                    and abs(item[a]['drift_mm']-sample['health'][a]['drift_mm'])<1.e-6
                    for a in lab.ARMS),'different original at tick '+str(t))
            if t>START:
                shot = t in (*BEFORE,AFTER-1,AFTER)
                trace.append(dict(tick=t,alarms=item['alarms'],slip=[item[a]['drift_mm'] for a in lab.ARMS],
                    deep=[item[a]['deep'] for a in lab.ARMS],kept=[len(item[a]['retained']) for a in lab.ARMS],
                    spans=material.spans(w.x[143],x) if shot else None,
                    shift_mm=float(np.linalg.norm(delta[5:9,11:13].mean(1),axis=1).max()) if shot else None))
    check(len(damage)%2==1 and len(trace)>0,'lost native state')
    # Ignore any later internal integration after the first alarm.
    fired = trace[-1]['tick']>ARRIVAL
    dead = sorted([damage[i:i+2] for i in range(1,len(damage),2)]) if fired else []
    return dict(error_mm=err,trace=trace,direct=damage[0] if fired else None,dead=dead)


def plan():
    p = previous.OUT
    r = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(HOME/previous.ID/'summary.json')
          and r['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and r['scores']==sha(p/'scores.json') and read(p/'start.json')==previous.plan(),
          'changed mechanical study')
    folder = HOME/run.ID
    q = folder/'recovery'
    s = read(q/'summary.json')
    check(sha(q/'summary.json')==source.PARENTS[run.ID][1]==sha(run.OUT/'recovery/summary.json')
          and s['scores']==sha(q/'scores.json')==sha(run.OUT/'recovery/scores.json')
          and s['physical']==sha(folder/'lock.json')==sha(run.OUT/'lock.json'),'changed source')
    rows = read(q/'scores.json')
    check(list(rows)==list(run.SLOTS),'different trials')
    cases,stopped = {},[]
    for n,x in rows.items():
        rec = x['recovery']
        t = x['support']['steps']
        if t==START:
            check(rec['updates']==2 and len(rec['events'])==26,'unexplained stop')
            stopped.append(n)
            continue
        check(t in (483,AFTER) and rec['updates']==3 and len(rec['events'])==32 and
              [e['start'] for e in rec['events'][26:]]==[464,464,470,470,476,476] and
              all(abs(e['step_m']-.0001)<1.e-12 and e['accepted'] and e['readback']
                  for e in rec['events'][26:]),'unexecuted return')
        cases[n] = t
    check(list(cases.values())==[483,AFTER,AFTER] and len(stopped)==1,'different horizons')
    model = run.first.reach.constants()[0]
    paths = [Path(__file__),lab.LUA,*(Path(m.__file__) for m in
            (lab,lab.specimen,lab.policy,material,source,previous,run.first.reach,sys.modules[type(model).__module__]))]
    return dict(id=ID,parent=PIN,source=s['physical'],cases=cases,stopped=stopped,reserve_um=PROFILES,
        inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},solver=lab.PHYSICS,
        adapter=sha256(adapter().encode()).hexdigest(),before=list(BEFORE),after=[AFTER-1,AFTER],
        authority=False,qualification=False,independent_trials=0,
        design='Replay only the last 0.30 mm pull if originally executed. Do not extend an earlier '
        'stop. All poses through step 464 fixed. Preserve the nine two-tick updates, axes, jaw '
        'geometry and measured rotations. Reduce total travel across the pair by 50, 100 or 200 '
        'microns, left only, equal or right only. Check original contact, slip, tear and three '
        'material span criteria at the original support, closed and open observations. When the '
        'recorded trial reached closure, apply the native cutter at the recorded third arrival '
        'angles and pose to the actual evolved sheet without imposing damage. Require all prior '
        'width checks, exact 14 edges, final two steps in band, no alarms and no degradation of '
        'an originally normal earlier stop. A fixed blade pose is only a counterfactual, no '
        'vision, motion permission or credit for cutting. No new safety limit or motion budget.')


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    runtime = lab.LuaRuntime()
    model = run.first.reach.constants()[0]
    rows = {}
    for n,t in cfg['cases'].items():
        w = lab.Replay(run.ID+'/'+n,runtime)
        check(len(w.x)==t,'changed physical horizon')
        w.code += blade(w,n,model)
        origin = sha256(w.x[462:464].tobytes()+w.tcp[463].tobytes()).hexdigest()
        profiles = {}
        for m in PROFILES:
            profiles[m] = simulate(w,m)
            print(n,m,profiles[m]['trace'][-1]['tick'],flush=True)
        rows[n] = dict(origin=origin,profiles=profiles)
    check(cfg==plan(),'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def normal(frames,ticks):
    return all(str(t) in frames and list(frames[str(t)])==list(material.STATIONS)
               and all(x['action']=='in_band' for x in frames[str(t)].values()) for t in ticks)


def grade(t,x):
    seq = x['trace']
    end = seq[-1]['tick']
    check(START<end<=t and [r['tick'] for r in seq]==list(range(START+1,end+1))
          and not any(r['alarms'] for r in seq[:-1]) and (end==t or seq[-1]['alarms'])
          and 0.<=x['error_mm']<1.e-6,'incomplete trace')
    frames = {}
    for r in seq:
        check(np.isfinite(r['slip']).all() and (r['alarms'] or
              min(r['deep'])>=2 and min(r['kept'])>=3 and max(r['slip'])<.15),'undisclosed slip')
        if r['spans'] is not None:
            frames[str(r['tick'])] = r['spans']
            for v in r['spans'].values():
                check(np.isfinite([v['mm'],v['mad']]).all() and v['mad']>=0.
                      and v['action']==('dispersion' if v['mad']>.15 else 'would_pull' if v['mm']>.12
                          else 'overstretch_veto' if v['mm']<-.12 else 'in_band'),'different width test')
    check(list(frames)==[str(k) for k in (*BEFORE,AFTER-1,AFTER) if k<=end],'different exposures')
    exact = [[24*j+11,24*j+11+k] for j in range(7) for k in (1,25)]
    ok = not seq[-1]['alarms'] and t==end
    return dict(error_mm=x['error_mm'],end=end,alarms=seq[-1]['alarms'],contacts=ok,frames=frames,
        before=normal(frames,[i for i in BEFORE if i<=t]),
        dead=x['dead'],direct=x['direct'],exact=x['dead']==exact and x['direct']==4 if t==AFTER else None,
        after=normal(frames,[AFTER-1,AFTER]) if t==AFTER else None,
        max_shift_mm=max((r['shift_mm'] for r in seq if r['shift_mm'] is not None),default=None),
        max_slip_mm=max(max(r['slip']) for r in seq),min_kept=min(min(r['kept']) for r in seq),
        min_deep=min(min(r['deep']) for r in seq))


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases']) and cfg['reserve_um']==PROFILES,'different profiles')
    expected = [[24*j+11,24*j+11+k] for j in range(7) for k in (1,25)]
    for n,q in rows.items():
        t = cfg['cases'][n]
        check(list(q['profiles'])==list(PROFILES),'missing intervention')
        for m,x in q['profiles'].items():
            check(0.<=x['error_mm']<1.e-6 and x['contacts']==(x['end']==t and not x['alarms'])
                  and (not x['contacts'] or x['max_slip_mm']<.15 and x['min_kept']>=3 and x['min_deep']>=2)
                  and x['before']==normal(x['frames'],[i for i in BEFORE if i<=t])
                  and (x['exact']==(x['dead']==expected and x['direct']==4)
                       and x['after']==normal(x['frames'],[AFTER-1,AFTER]) if t==AFTER
                       else x['exact'] is x['after'] is x['direct'] is None and x['dead']==[]),
                  'changed contrast')
            if m=='original':
                check(x['contacts'] and x['exact'] is not False,'unmatched native control')
    modes = {}
    for m in PROFILES:
        trials = [q['profiles'][m] for q in rows.values()]
        long = [x for x in trials if x['exact'] is not None]
        good = [x for x in long if x['contacts'] and x['before'] and x['exact'] and x['after']]
        kept = all(not q['profiles']['original']['before'] or q['profiles'][m]['before'] for q in rows.values())
        modes[m] = dict(contacts=sum(x['contacts'] for x in trials),early=trials[0]['before'],
            before=sum(x['before'] for x in long),exact=sum(x['exact'] for x in long),
            after=sum(x['after'] for x in long),joint=len(good),retained=kept,
            candidate=len(good)==2 and kept and all(x['contacts'] for x in trials),
            max_slip_mm=max(x['max_slip_mm'] for x in trials),
            max_shift_mm=max((x['max_shift_mm'] for x in long if x['max_shift_mm'] is not None),default=None))
    return dict(modes=modes,profiles=len(rows)*len(PROFILES),starts=len({q['origin'] for q in rows.values()}),
        cut_starts=len({q['origin'] for n,q in rows.items() if cfg['cases'][n]==AFTER}),
        stopped=cfg['stopped'],authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = {n:dict(origin=q['origin'],profiles={m:grade(cfg['cases'][n],x) for m,x in q['profiles'].items()})
            for n,q in read(OUT/'predictions.json').items()}
    summary = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(cfg,sys.argv[2])
