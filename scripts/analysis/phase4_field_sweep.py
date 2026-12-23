"""Test unmodified optical proposals on copies of the two measured staged states."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_stage_replay as source
import phase4_chain_centring_replay as earlier
from phase4_field_stage_replay import trial,ROOT,HOME,DATA,SLOTS,STAGE,read,sha,emit,verified_file,lock,check
from phase4_chain_centring_replay import native,old,chain,OFFSETS

ID = 'phase4_field_sweep_v1'
OUT = DATA/ID
PIN = '497648157fc99ec9d83bbfb906cbd460485cbe6f7f2ed0b960a503f30b654bef'


def registration():
    report = read(source.OUT/'summary.json')
    check(sha(source.OUT/'summary.json')==PIN==sha(HOME/source.ID/'summary.json') and
          sha(source.OUT/'lock.json')==report['lock'] and read(source.OUT/'lock.json')==lock(source.OUT)
          and sha(source.OUT/'scores.json')==report['scores'] and report['parent']==sha(source.FIELD/'summary.json')
          and sha(trial.OUT/'lock.json')==read(source.FIELD/'summary.json')['physical']
          and list(OFFSETS)==[0.,-.05,.05],'different plan or comparator')
    files = [Path(__file__),*[Path(m.__file__) for m in (source,earlier,native,old.stage.native,chain,trial)]]
    return dict(id=ID,parent=PIN,physical=sha(trial.OUT/'lock.json'),source=report['lock'],
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Use only the reserved optical endpoints and measured orientations. For both staged states '
        'require no new constraint loss at the start and the exact central row-seven pattern at the end. '
        'Reuse both lateral perturbations from the earlier centring analysis for sensitivity only. '
        'No alternate motion, proposal selection, dynamic success or qualification credit.',
        offsets_mm=list(OFFSETS),authority=False,qualification=False,independent_trials=0)


def proposals():
    rows = read(source.OUT/'predictions.json')['rows']
    result = {}
    for n,row in rows.items():
        r = row['reservation']
        if not r or not r['proposal']:
            result[n] = None
            continue
        a = row['placement']
        current = a['staged']['proof']
        p = r['proposal']
        check(not a['staged']['reason'] and p['start_q']==current['q'] and p['end_q']==current['end_q']
              and p['digests']==[a['rows'][k]['digest'] for k in STAGE]
              and p['closures']==2 and p['prefix']==5 and p['stamp']==current['stamp'],
              'unreserved endpoints')
        result[n] = dict(q=current['q'],end_q=current['end_q'],travel_mm=current['travel_mm'],
                         ticks=[a['rows'][k]['steps'] for k in STAGE],digests=p['digests'])
    check(list(result)==list(SLOTS),'changed slots')
    return dict(rows=result)


def predict(pin):
    cfg = registration()
    check(pin==cfg['parent'] and not OUT.exists(),'wrong source or repeated study')
    data = proposals()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def test(n,plan,files,model,runtime):
    if plan is None:
        return None
    def locate(tag):
        return verified_file(trial.OUT,n,files,tag)
    original = read(locate('uncut.json'))
    baseline = native.base.DamageBaseline(original)
    edges = np.asarray(read(locate('final.json')),dtype=int).reshape(-1,3)
    saved = edges.copy()
    check(native.exact(original,0) and native.exact(edges,5) and plan['ticks']==[387,388],
          'wrong initial topology or timestep')
    a,b = [model.pose(np.asarray(plan[k])) for k in ('q','end_q')]
    check(.20<=plan['travel_mm']<=2. and abs(plan['travel_mm']-chain.distance(a[:,3],b[:,3]))<1.e-8,
          'changed planned travel')
    results = []
    with np.load(locate('support.npz'),allow_pickle=False) as raw:
        x,u,v = raw['nodes'],raw['u'],raw['v']
    for t in plan['ticks']:
        xyz = x[t-1]
        initial = native.sweep(runtime,model,a,xyz,edges.copy())
        room = min(chain.clearance(model,b,p,v) for p in xyz[7,11:13])
        front = xyz[5,11:13].mean(0)
        aligned = all(chain.control.stage.alignment(model,p,front,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (a,b))
        perturbations = []
        for mm in OFFSETS:
            end = b.copy()
            end[:,3] += .001*mm*u
            new = native.sweep(runtime,model,end,xyz,edges.copy())
            measured = native.describe(new,baseline)
            perturbations.append(dict(measured,offset_mm=mm,exact=bool(native.exact(new,7))))
        results.append(dict(tick=t,intact=bool(np.array_equal(initial,saved.ravel())),
                            room_mm=float(room),aligned=bool(aligned),trials=perturbations))
    check(np.array_equal(saved,edges),'input mutated')
    return results


def summarize(plans,results):
    check(list(plans)==list(results)==list(SLOTS),'missing proposal')
    counts = dict(proposals=0,exact_both=0,states=0,intact=0,sensitivity=0,exact_shifted=0)
    for n,plan in plans.items():
        shots = results[n]
        if plan is None:
            check(shots is None,'unearned movement')
            continue
        check([v['tick'] for v in shots]==plan['ticks']==[387,388],'wrong snapshot order')
        counts['proposals'] += 1
        ok = True
        for s in shots:
            counts['states'] += 1
            counts['intact'] += s['intact']
            check([x['offset_mm'] for x in s['trials']]==list(OFFSETS),'different tolerance sweep')
            for x in s['trials']:
                check(not x['exact'] or x['lost']==14 and not x['off_centre'],'wrong topology credit')
            ok &= s['intact'] and s['trials'][0]['exact'] and s['room_mm']>.30 and s['aligned']
            counts['sensitivity'] += 2
            counts['exact_shifted'] += sum(x['exact'] for x in s['trials'][1:])
        counts['exact_both'] += ok
    return dict(counts=counts,independent_trials=0,executed_third=0,authority=False,qualification=False)


def score(pin):
    cfg = registration()
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==cfg and read(OUT/'predictions.json')==proposals()
          and not (OUT/'scores.json').exists(),'unsealed plan')
    plans = proposals()['rows']
    files = read(trial.OUT/'lock.json')
    model,runtime = trial.first.reach.constants()[0],old.stage.native.LuaRuntime()
    with chdir(OUT):
        results = {n:test(n,p,files,model,runtime) for n,p in plans.items()}
    outcome = summarize(plans,results)
    check(cfg==registration() and read(OUT/'lock.json')==lock(OUT),'source changed')
    emit(OUT/'scores.json',dict(rows=plans,results=results))
    emit(OUT/'summary.json',dict(outcome,parent=PIN,scores=sha(OUT/'scores.json'),lock=pin))
    print(outcome,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
