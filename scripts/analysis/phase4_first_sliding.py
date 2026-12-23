"""Localize motion at the first return, including tangential saturation inside the native solver."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_contact_checkpoint as lab
import phase4_common_origin as reference
from phase4_common_origin import trial,ROOT,HOME,DATA,read,sha,check,emit,lock,ARMS

ID = 'phase4_first_sliding_v1'
OUT = DATA/ID
PIN = '071d98f50109f605e1bc2061bbc174b4e9723afaad9acdc45e3417d05e3828cc'
START,END = 415,440


def plan(pin):
    p = HOME/reference.ID
    check(pin==PIN==sha(p/'summary.json')==sha(reference.OUT/'summary.json')
          and sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(reference.OUT/'scores.json')
          and read(p/'start.json')==reference.plan(reference.PIN) and lab.ARMS==ARMS,
          'unverified matched origins')
    files = [Path(__file__),lab.LUA,*(Path(m.__file__) for m in
             (reference,lab,lab.specimen,lab.policy,lab.simtools)),lab.specimen.TISSUE/'tissue.lua',
             lab.specimen.TISSUE/'bilateral_contact_v1.lua']
    return dict(id=ID,source=PIN,physics=lab.PHYSICS,window=[START,END],
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective V4. Track identical persistent nodes on both arms alongside the '
        'original safety calculation. Add read-only capture of the native sliding table after '
        'each tissue step. Verify all material nodes, active and retained identities and health '
        'against the original from step 354 through 440. Record onset of solver saturation, '
        'contact loss and peak consecutive local tangential shift, peak axial change of the '
        'fixed cohort and motion of the four outer points. Include both moving and holding '
        'ticks. Never infer a measured force, adjust physics or change the safety monitor.')


def schedule():
    rows = read(HOME/reference.ID/'scores.json')['rows']
    return {n:{k:r[k]['ids'] for k in ARMS} for n,r in rows.items()}


def predict(pin):
    cfg = plan(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(fixed=schedule()))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def with_sliding(w,poses):
    # Only the output part of the existing replay adapter changes, after tissueStep().
    raw = lab.execute
    def record(runtime,source):
        key = '    out[i]=table.concat(line,\' \')'
        extra = """    for arm=1,2 do
        local g=snapshotGrip(arm)
        local keys={}
        for k in pairs(g.sliding) do keys[#keys+1]=k-1 end
        table.sort(keys)
        line[#line+1]='|'..table.concat(keys,',')
    end
"""
        check(source.count(key)==1,'unknown adapter')
        lines = raw(runtime,source.replace(key,extra+key))
        rows = []
        for text in lines:
            prefix,*parts = text.split('|')
            rows.append(prefix.rstrip())
            trace.append({a:[int(x) for x in p.strip().split(',') if x]
                          for a,p in zip(ARMS,parts,strict=True)})
        return rows
    trace = []
    with patch.object(lab,'execute',record):
        for step,x in w.simulate(poses):
            yield step,x,trace[step['step']-1]


def verified(w,t,item,x):
    ref = w.record['monitor'][t-1]
    delta = float(np.max(1000.*np.linalg.norm(x-w.x[t-1],axis=2)))
    check(not item['alarms'] and delta<1.e-6 and all(
        sorted(item[a]['active'])==sorted(c['node'] for c in ref['contacts'][a])
        and item[a]['retained']==sorted(ref['health'][a]['retained'])
        and abs(item[a]['drift_mm']-ref['health'][a]['drift_mm'])<1.e-6 for a in ARMS),
        'original state mismatch')
    return delta


def points(x,pose,side,ids):
    return (x.reshape(-1,3)[ids]-pose[side,:,3])@pose[side,:,:3]


def step_row(w,idx,fixed,t,pose,x,oldpose,oldx,oldids,item,slide):
    arm = ARMS[idx]
    axis = w.u if idx==0 else -w.u
    shift = (pose[idx,:,3]-w.start[idx,:,3])@axis
    inc = float(1000.*((pose[idx,:,3]-oldpose[idx,:,3])@axis))
    ids = sorted(item[arm]['active'])
    check(set(fixed)<=set(ids) and len(fixed)>=3,'wrong persistent set')
    now = points(x,pose,idx,fixed)
    before = points(oldx,oldpose,idx,fixed)
    change = 1000.*np.linalg.norm((now-before)[:,[0,2]],axis=1)
    def offsets(nodes):
        return 1000.*((x-w.x[352]).reshape(-1,3)[nodes]@axis-shift)
    outer = offsets([24*k+(1 if idx==0 else 22) for k in range(4,8)])
    return dict(t=t,increment_mm=inc,active=ids,lost=sorted(set(oldids)-set(ids)),
        added=sorted(set(ids)-set(oldids)),saturated=slide[arm],step_mm=change.tolist(),
        axial_mm=offsets(fixed).tolist(),outer_mm=outer.tolist(),safety_mm=item[arm]['drift_mm'])


def compare(w,ids):
    worst = 0.
    series = {k:[] for k in ARMS}
    oldx,oldpose = w.x[352],w.tcp[352]
    for item,x,sliding in with_sliding(w,w.tcp[353:END]):
        t = item['step']+353
        worst = max(worst,verified(w,t,item,x))
        if t>=START:
            for idx,a in enumerate(ARMS):
                oldids = [c['node'] for c in w.record['monitor'][t-2]['contacts'][a]]
                row = step_row(w,idx,ids[a],t,w.tcp[t-1],x,oldpose,oldx,oldids,item,sliding)
                series[a].append(row)
        oldx,oldpose = x,w.tcp[t-1]
    return dict(max_error_mm=worst,steps=t-353,arms=series)


def describe(q,fixed,ref):
    check([r['t'] for r in q]==list(range(START,END+1)) and fixed==ref['ids'],'wrong period')
    for r in q:
        check(len(fixed)==len(r['step_mm'])==len(r['axial_mm']) and
              set(fixed)<=set(r['active']) and r['safety_mm']<.15 and
              r['saturated']==sorted(set(r['saturated'])) and
              all(0<=i<336 for i in r['saturated']),'invalid step')
    for r in (q[0],q[-1]):
        v = ref['samples'][str(r['t'])]
        for key,raw in (('outer_mm','outer'),('axial_mm','contacts')):
            check(np.allclose(np.asarray(v[raw])-v['tip'],r[key],rtol=0.,atol=1.e-6),'unmatched endpoint')
    steps = q[1:]
    for a,b in zip(q,steps):
        check(b['lost']==sorted(set(a['active'])-set(b['active'])) and
              b['added']==sorted(set(b['active'])-set(a['active'])),'wrong contact turnover')
    def first(test):
        return next((r['t'] for r in steps if test(r)),None)
    med = [float(np.median(r['step_mm'])) for r in steps]
    axial = np.array([np.median(np.abs(r['axial_mm'])) for r in q])
    changes = np.abs(np.diff(axial))
    return dict(n=len(fixed),first_loss=first(lambda r:r['lost']),first_add=first(lambda r:r['added']),
        first_saturation=first(lambda r:set(fixed)&set(r['saturated'])),peak_tick=START+1+int(np.argmax(med)),
        peak_step_mm=max(med),peak_axial_tick=START+1+int(np.argmax(changes)),
        peak_axial_change_mm=float(changes.max()),initial_mm=float(axial[0]),final_mm=float(axial[-1]),
        safety_mm=max(r['safety_mm'] for r in q))


def summarize(fixed,rows):
    base = read(HOME/reference.ID/'scores.json')['rows']
    check(list(rows)==list(fixed)==list(base) and all(r['steps']==END-353 and r['max_error_mm']<1.e-6
          for r in rows.values()),'lost series')
    results = {n:{a:describe(v['arms'][a],fixed[n][a],base[n][a]) for a in ARMS} for n,v in rows.items()}
    return dict(results=results,verified_steps=sum(r['steps'] for r in rows.values()),
           authority=False,qualification=False,independent_trials=0)


def score(pin):
    fixed = schedule()
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and
              read(OUT/'start.json')==plan(PIN) and read(OUT/'predictions.json')==dict(fixed=fixed)
              and not (OUT/'scores.json').exists(),'unregistered analysis')
    verify()
    runtime = lab.LuaRuntime()
    rows = {n:compare(lab.Replay(trial.ID+'/'+n,runtime),ids) for n,ids in fixed.items()}
    s = summarize(fixed,rows)
    verify()
    emit(OUT/'scores.json',dict(fixed=fixed,rows=rows))
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
