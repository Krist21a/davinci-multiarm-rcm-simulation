"""Locate the shared entry-side contact in the native blade sweep. Forensic only."""
from pathlib import Path
import sys
import numpy as np

import phase4_reacquire_cut as cut
from phase4_reacquire_cut import (ROOT,HOME,DATA,SLOTS,check,sha,read,emit,lock,lab,trial,source,
                                  METHODS,EXPECTED,ref,earlier)

ID = 'phase4_reacquire_sweep_v1'
OUT = DATA/ID
PIN = 'f67efd7d243bf5f65a69eee1d89631f890e0084179397d8c616271e60b48f09e'
EXTRA = [[10,11],[11,34],[11,35]]
TARGET = EXPECTED[10:]
SAMPLES = dict(control=[354,355,405],recovered=[483,484,516,534])
# Run the same triangle test with a zero-length segment for each endpoint.
# The bisection queries distances only. Decisions always use the actual cut radius.
DIAGNOSTIC = r"""
assert(#sectors==20)
local function closest(a,b)
    local best,part=.05,0
    for j,tr in ipairs(sectors) do
        local function hit(d) return nearTri(a,b,tr[1],tr[2],tr[3],d*d) end
        if hit(best) then
            local low,high=0,best
            for _=1,36 do
                local mid=.5*(low+high)
                if hit(mid) then high=mid else low=mid end
            end
            best,part=high,j
        end
    end
    assert(part>0)
    return 1000*best,part
end
local rows={string.format('%.17g',1000*T.p.cut_radius)}
for _,x in ipairs(frames) do
    local row={}
    local function push(v) row[#row+1]=string.format('%.17g',v) end
    local function inside(a,b)
        for _,tr in ipairs(sectors) do
            if nearTri(a,b,tr[1],tr[2],tr[3],T.p.cut_radius^2) then return 1 end
        end
        return 0
    end
    for _,e in ipairs(probes) do
        local a,b=x[e[1]+1],x[e[2]+1]
        local d,j=closest(a,b)
        push(d)
        push(j)
        push(inside(a,b))
    end
    for _,s in ipairs(T.springs) do
        if s.alive and inside(x[s.a],x[s.b])==1 then
            push(math.min(s.a,s.b)-1)
            push(math.max(s.a,s.b)-1)
        end
    end
    rows[#rows+1]=table.concat(row,' ')
end
return table.concat(rows,'\n')
"""


def plan(pin):
    p = HOME/cut.ID
    s = read(p/'summary.json')
    check(pin==PIN==sha(p/'summary.json')==sha(cut.OUT/'summary.json') and
          s['scores']==sha(p/'scores.json')==sha(cut.OUT/'scores.json') and
          s['lock']==sha(p/'lock.json')==sha(cut.OUT/'lock.json') and lock(cut.OUT)==read(p/'lock.json')
          and sha(HOME/trial.ID/'lock.json')==sha(trial.OUT/'lock.json')==read(p/'start.json')['physical']
          and cut.summarize(read(p/'scores.json'),read(p/'start.json'))['profiles']==29,
          'different crossed cuts')
    paths = [Path(__file__),lab.LUA,*(Path(m.__file__) for m in (cut,lab,earlier,lab.specimen))]
    return dict(id=ID,comparison=pin,samples=SAMPLES,extra=EXTRA,target=TARGET,probes=[[11,11],*EXTRA,*TARGET],
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},solver=lab.PHYSICS,
                authority=False,qualification=False,independent_trials=0,
                design='Retrospective attribution of three extra links sharing node 11. Reproduce every '
                'direct hit from the original swept triangles, closed pose and material. Measure the point '
                'and all candidate segments. Compare the first pair, final recorded rest and closure. '
                'No change to the blade, radius, trajectory or solver. Early queries use the same final '
                'pose retrospectively. No causal prediction, parameter search or authorization.')


def sample(w,control):
    poses = cut.paths(w,control)['recovered'][:534-353]
    for t,(state,x) in enumerate(w.simulate(poses),354):
        check(not state['alarms'],'unmatched held state')
        if t<=516:
            check(np.max(np.linalg.norm(w.x[t-1]-x,axis=2))*1000.<1.e-6,'different support')
    check(t==534,'incomplete hold')
    return dict(control=[control.x[t-1] for t in SAMPLES['control']],
                recovered=[w.x[t-1] if t<=516 else x for t in SAMPLES['recovered']])


def witness(w,model,q,frames,cfg):
    # Reuse native helpers, spring topology, both pivot axes and the sector loop verbatim.
    setup = lab.LUA.read_text(encoding='utf8').split('for i=1,2 do\n    assert(configureContact',1)[0]
    check('assert(count==10)' in setup and 'tissueStep()' not in setup,'different initial mesh')
    head = earlier.SHUTTER.split('local saved = sim.getObjectMatrix',1)[1].split('local n=tissueCut',1)[0]
    body = lab.native().split('function tissueCut(index,oldAngle,newAngle)',1)[1]
    sectors = body[body.index('    local Q=sim.getObjectPosition'):body.index('    local r2,n=T.p.cut_radius')]
    code = (w.code+cut.blade(q,model,0)+setup+head+'local arm,oldAngle,newAngle=arms[3],.5,0\n'+sectors+
            'local frames='+lab.simtools.lua([x.reshape(-1,3).tolist() for x in frames])+'\n'+
            'local probes='+lab.simtools.lua(cfg['probes'])+'\n'+DIAGNOSTIC)
    radius,*lines = lab.execute(w.runtime,code)
    check(len(lines)==len(frames),'missing comparison')
    result = []
    for line in lines:
        z = np.fromstring(line,sep=' ')
        n = len(cfg['probes'])*3
        probes = z[:n].reshape(-1,3)
        hits = sorted(z[n:].reshape(-1,2).astype(int).tolist())
        result.append(dict(radius_mm=float(radius),direct=hits,distances_mm=probes[:,0].tolist(),
                           closest_sector=probes[:,1].astype(int).tolist(),hit=probes[:,2].astype(bool).tolist()))
    return result


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists(),'previous comparison')
    runtime = lab.LuaRuntime()
    model = source.run.first.reach.constants()[0]
    prior = read(HOME/cut.ID/'scores.json')
    raw = {}
    for n,g in read(HOME/cut.ID/'start.json')['cases'].items():
        w = lab.Replay(trial.ID+'/'+n,runtime)
        control = lab.Replay(g+'/'+n,runtime)
        frames = sample(w,control)
        row = raw[n] = {}
        basis = np.asarray([w.u,w.v,np.cross(w.u,w.v)])
        check(np.allclose(basis@basis.T,np.eye(3),rtol=0.,atol=1.e-6),'wrong sheet basis')
        for key,seq in frames.items():
            node = [x[0,11] for x in seq]
            measures = {}
            for m,q in prior[n]['input'][key]['poses'].items():
                measures[m] = None if q is None else witness(w,model,q,seq,cfg)
            row[key] = dict(measures=measures,motion_mm=[(1000.*(basis@(v-w.x[352,0,11]))).tolist()
                                                        for v in node])
        print(n,'checked',flush=True)
    check(cfg==plan(pin),'changed trial')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(raw,cfg,prior):
    check(list(raw)==list(prior)==list(SLOTS) and cfg['samples']==SAMPLES
          and cfg['probes']==[[11,11],*EXTRA,*TARGET] and not cfg['authority'],'wrong probes')
    profiles = points = extra = 0
    margins = dict(hit=[],clear=[])
    early = {k:[0]*len(v) for k,v in SAMPLES.items()}
    for n,r in raw.items():
        for key,ticks in SAMPLES.items():
            values = r[key]
            check(list(values['measures'])==list(METHODS) and
                  np.shape(values['motion_mm'])==(len(ticks),3) and
                  np.isfinite(values['motion_mm']).all(),'incomplete poses')
            for m,frames in values['measures'].items():
                baseline = prior[n]['profiles'][key][m]
                check((baseline is None)==(frames is None),'changed refusal')
                if frames is None:
                    continue
                for i,(t,x) in enumerate(zip(ticks,frames,strict=True)):
                    hits = x['direct']
                    distances = x['distances_mm']
                    check(x['radius_mm']==.3 and len(distances)==len(x['closest_sector'])==8
                          and all(1<=v<=20 for v in x['closest_sector'])
                          and np.isfinite(distances).all() and min(distances)>=0.
                          and x['hit']==[d<=x['radius_mm'] for d in distances] and
                          x['hit'][1:]==[e in hits for e in cfg['probes'][1:]]
                          and (not x['hit'][0] or all(x['hit'][1:4])),'inconsistent proximity')
                    early[key][i] += int(x['hit'][0])
                rec = baseline['raw']
                check(len(hits)==rec['direct'] and sorted(EXPECTED[:10]+hits)==rec['dead'],
                      'changed direct hit set')
                bad = any(v not in TARGET for v in hits)
                profiles += 1
                extra += int(bad)
                points += int(bad and x['hit'][0])
                margins['hit' if bad else 'clear'].append(distances[0]-.3)
    return dict(profiles=profiles,extra=extra,shared_point=points,point_hits=early,
                clearance_mm={k:[min(v),max(v)] if v else None for k,v in margins.items()},
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(OUT/'start.json')
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==plan(cfg['comparison'])
          and not (OUT/'scores.json').exists(),'wrong or reused sweep')
    raw = read(OUT/'predictions.json')
    summary = summarize(raw,cfg,read(HOME/cut.ID/'scores.json'))
    emit(OUT/'scores.json',raw)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
