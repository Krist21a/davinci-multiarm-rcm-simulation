"""Transfer a complete prescribed excursion to original V16 grasps; no visual decisions."""
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_return_reserve as earlier
from phase4_return_reserve import HOME,ROOT,DATA,sha,read,check,emit,lock,lab,material,run,source

ID = 'phase4_reserve_transfer_v2'
OUT = DATA/ID
PIN = '40dae9dcd20bfd064ba552238a9d0c181b2c86ee9bb5d4ae3a475c85edd3a774'
BASE = source.CONTROL
ORIGIN = 353
DELAY = 484-ORIGIN
TIMES = (374,375,390,391,394,409,462,463)
MODES = {'full':[0,0],'right':[0,-100],
         **{f'corner_{a}_{b}':[a,-100+b] for a,b in product((-10,10),repeat=2)}}
EXPECTED = [[24*j+11,24*j+11+k] for j in range(7) for k in (1,25)]


def commands():
    r = read(source.dual.evidence(run.OUT/run.SLOTS[2],read(run.OUT/'lock.json'),'run.json'))
    steps = r['recovery']['increments']
    check(len(steps)==126 and r['recovery']['steps']==484,'unexpected increments')
    pairs = []
    for a,b in zip(steps[::2],steps[1::2],strict=True):
        check([a['kind'],b['kind']]==list(lab.ARMS) and
              a['start']==b['start']==a['end']-2==b['end']-2 and a['step_m']==b['step_m']
              and all(x['closed'] and x['accepted'] and x['readback'] and x['closures']==2
                      for x in (a,b)),'irregular step')
        pairs.append([a['start'],a['step_m']])
    return pairs


def plan():
    p = earlier.OUT
    r = read(p/'summary.json')
    q = HOME/BASE
    check(sha(p/'summary.json')==PIN==sha(HOME/earlier.ID/'summary.json')
          and r['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and r['scores']==sha(p/'scores.json') and read(p/'start.json')==earlier.plan()
          and [k for k,v in r['modes'].items() if v['candidate']]==['right_100']
          and sha(q/'resume/summary.json')==source.PARENTS[BASE][1]==sha(DATA/BASE/'resume/summary.json')
          and read(q/'resume/summary.json')['physical']==sha(q/'lock.json')==sha(DATA/BASE/'lock.json'),
          'changed contrast')
    return dict(id=ID,prior='v1 stopped at adapter setup before the first replay',parent=PIN,baseline=sha(q/'lock.json'),slots=list(run.SLOTS),
        inputs={**earlier.plan()['inputs'],Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},
        schedule=commands(),modes=MODES,steps=list(TIMES),solver=lab.PHYSICS,
        authority=False,qualification=False,independent_trials=0,
        design='Test transfer, no alteration to any run. Reproduce 110 native V16 steps from second park '
        'through actual third closure and park. Then insert the prescribed 131-tick support challenge '
        'before its third approach. Use fixed original tool rotations, original V16 third blade pose '
        'and native cut on each new mesh. Compare requested full return, one 0.10 mm right waypoint '
        'withheld, and all four corners of a 0.010 mm per-arm transverse readback error in the latter '
        'trajectory. Errors are simulated endpoint deviations, not larger commands. No extra motion '
        'on an original refusal. Require no contact alarms, normal three widths on both confirmation '
        'ticks and all six pre-closure exposures, exact 14 dead edges, normal three widths on both '
        'return ticks. Report blocked paths and all nominal losses, group repeated initial states. '
        'Terminal widths alone cannot promote a policy or prove completion.')


def trajectory(start,u,schedule,mode):
    check(mode in MODES and len(schedule)==63 and [s[0] for s in schedule[-9:]]==list(range(464,482,2))
          and np.isfinite(start).all() and start.shape==(2,3,4) and abs(u@u-1.)<1.e-7,'wrong transfer')
    offsets = np.zeros((DELAY+110,2))
    previous = ORIGIN
    for i,(t,step) in enumerate(schedule):
        check(previous<=t and t+2<=484 and 0.<abs(step)<=.00005+1.e-15,'invalid clock')
        offsets[t-ORIGIN:] += step
        if i>=54:
            offsets[t-ORIGIN:] += np.array(MODES[mode])*1.e-6/9.
        previous = t+2
    check(np.allclose(offsets[-1]*1.e6,MODES[mode],atol=1.e-9,rtol=0.) and
          np.allclose(offsets[60],-.0015,atol=1.e-12,rtol=0.) and (offsets[129:]==offsets[-1]).all(),
          'wrong motion path')
    path = np.broadcast_to(start,(len(offsets),2,3,4)).copy()
    path[:,:,:,3] += offsets[:,:,None]*np.outer([-1.,1.],u)
    return path


def blade(w,n,model,delay):
    d = read(source.dual.evidence(DATA/BASE/n,read(HOME/BASE/'lock.json'),'run.json'))
    shot = d['third_arrival']
    event = w.record['tissue']['cut_events'][2]
    check(shot['steps']==409 and event['t']==shot['stamp'] and event['constraints']==4 and
          shot['q']==d['cycles']['2']['actions'][4]['before']['psm2']['q']
          and d['third_park']['steps']==463 and all(
          d[k]['steps']==t for k,t in zip(run.bridge.chain.tags(2),TIMES,strict=True)),
          'wrong reference blade')
    pose = model.pose(np.asarray(shot['q']))
    tip = pose[:,3]
    pairs = [(pose[:,:3]@p+tip,pose[:,:3]@a) for p,a in model.blade_local()]
    return 'local cutter='+lab.simtools.lua(dict(step=409-lab.INDEX+delay,
        positions=[tip.tolist(),*[p.tolist() for p,a in pairs]],axes=[a.tolist() for p,a in pairs]))+'\n'


def replay(w,n,model,schedule,mode):
    control = mode=='reference'
    delay = 0 if control else DELAY
    path = w.tcp[353:463] if control else trajectory(w.start,w.u,schedule,mode)
    execute = lab.execute
    damage,trace = [],[]
    def capture(runtime,script):
        header,*rows = execute(runtime,script)
        damage.extend(map(int,header.split()))
        return rows
    err = 0.
    code = earlier.adapter()
    with (patch.object(lab,'execute',capture),patch.object(lab,'LUA') as loader,
          patch.object(w,'code',w.code+blade(w,n,model,delay))):
        loader.read_text.return_value = code
        for item,x in w.simulate(path):
            tick = ORIGIN+item['step']
            if control:
                actual = w.record['monitor'][tick-1]
                err = max(err,float(1000.*np.linalg.norm(x-w.x[tick-1],axis=2).max()))
                check(not item['alarms'] and err<1.e-6 and all(
                    sorted(item[a]['active'])==sorted(c['node'] for c in actual['contacts'][a])
                    and item[a]['retained']==sorted(actual['health'][a]['retained'])
                    and abs(item[a]['drift_mm']-actual['health'][a]['drift_mm'])<1.e-6
                    for a in lab.ARMS),'unmatched V16')
            shot = tick-delay in TIMES or not control and tick in (483,484)
            trace.append(dict(tick=tick,alarms=item['alarms'],slip=[item[a]['drift_mm'] for a in lab.ARMS],
                deep=[item[a]['deep'] for a in lab.ARMS],kept=[len(item[a]['retained']) for a in lab.ARMS],
                spans=material.spans(w.x[143],x) if shot else None))
    fired = trace[-1]['tick']>409+delay
    dead = sorted([damage[i:i+2] for i in range(1,len(damage),2)]) if fired else []
    check(not control or dead==EXPECTED and damage[0]==4 and len(trace)==110,'unmatched baseline')
    return dict(error_mm=err if control else None,trace=trace,dead=dead,direct=damage[0] if fired else None)


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    runtime = lab.LuaRuntime()
    model = run.first.reach.constants()[0]
    rows = {}
    for n in cfg['slots']:
        w = lab.Replay(BASE+'/'+n,runtime)
        origin = sha256(w.x[351:353].tobytes()+w.start.tobytes()).hexdigest()
        profiles = {}
        for mode in ('reference',*MODES):
            profiles[mode] = replay(w,n,model,cfg['schedule'],mode)
            print(n,mode,profiles[mode]['trace'][-1]['tick'],flush=True)
        rows[n] = dict(origin=origin,profiles=profiles)
    check(cfg==plan(),'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(m,x):
    ref = m=='reference'
    seq = x['trace']
    end = seq[-1]['tick']
    ticks = TIMES if ref else (483,484,*(v+DELAY for v in TIMES))
    check([v['tick'] for v in seq]==list(range(ORIGIN+1,end+1)) and end<=ticks[-1]
          and (end==ticks[-1] or seq[-1]['alarms']) and not any(v['alarms'] for v in seq[:-1]),
          'incomplete replay')
    frames = {str(v['tick']):v['spans'] for v in seq if v['spans'] is not None}
    check(list(frames)==[str(t) for t in ticks if t<=end],'missing view')
    for step in seq:
        check(np.isfinite(step['slip']).all() and (step['alarms'] or
              min(step['deep'])>=2 and min(step['kept'])>=3 and max(step['slip'])<.15),'invalid contact')
    return dict(frames=frames,error_mm=x['error_mm'],end=end,alarms=seq[-1]['alarms'],
                dead=x['dead'],direct=x['direct'],exact=x['direct']==4 and x['dead']==EXPECTED,
                before=earlier.normal(frames,ticks[:-2]),after=earlier.normal(frames,ticks[-2:]),
                max_slip_mm=max(max(v['slip']) for v in seq),min_kept=min(min(v['kept']) for v in seq),
                min_deep=min(min(v['deep']) for v in seq))


def summarize(rows,cfg):
    check(list(rows)==cfg['slots'] and cfg['modes']==MODES,'different series')
    result = {}
    modes = ['reference',*MODES]
    for m in modes:
        ref = m=='reference'
        ticks = TIMES if ref else (483,484,*(v+DELAY for v in TIMES))
        passed = []
        for q in rows.values():
            check(list(q['profiles'])==modes,'missing path')
            x = q['profiles'][m]
            check(x['before']==earlier.normal(x['frames'],ticks[:-2])
                  and x['after']==earlier.normal(x['frames'],ticks[-2:])
                  and x['exact']==(x['direct']==4 and x['dead']==EXPECTED)
                  and (x['alarms'] or x['end']==ticks[-1] and x['max_slip_mm']<.15
                       and x['min_kept']>=3 and x['min_deep']>=2)
                  and (not ref or x['exact'] and not x['alarms'] and 0.<=x['error_mm']<1.e-6),
                  'changed result')
            if not x['alarms'] and x['exact'] and x['before'] and x['after']:
                passed.append(q['origin'])
        samples = [q['profiles'][m] for q in rows.values()]
        result[m] = dict(contacts=sum(not x['alarms'] for x in samples),
            before=sum(x['before'] for x in samples),exact=sum(x['exact'] for x in samples),
            after=sum(x['after'] for x in samples),joint=len(passed),unique_pass=len(set(passed)))
    return dict(modes=result,profiles=len(rows)*len(modes),starts=len({q['origin'] for q in rows.values()}),
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = {n:dict(origin=q['origin'],profiles={m:grade(m,x) for m,x in q['profiles'].items()})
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
