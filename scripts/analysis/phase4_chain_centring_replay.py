"""Compare third-stroke lateral offsets on measured states. No simulated movement or endpoint credit."""
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_visual_chain_v3 as exp
import phase4_chain_direction_audit as parent
import phase4_chain_centring as local
from phase4_chain_replay import chain,old,lock
from run_phase4_visual_chain_v3 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS

ID = 'phase4_chain_centring_v1'
OUT = DATA/ID
PINS = ('2d9b7b6171083990130ace1031c80e17c2950ec2bdf8f3375d4bfb84542b6014','d31927afc34e6b12cb923161a4431c40b3cdd71caa923137e00801d9c242e3c7')
SOURCES = (exp.previous,exp)
native = parent.previous.native
OFFSETS = (0.,-.05,.05)


def registration():
    for module,pin in zip(SOURCES,PINS,strict=True):
        path = HOME/module.ID/'chain'
        report = read(path/'summary.json')
        check(sha(path/'summary.json')==pin and sha(path/'lock.json')==report['lock']
              and sha(path/'scores.json')==report['scores'] and sha(path.parent/'lock.json')==report['physical'],
              'wrong parent')
    files = [Path(__file__),*(Path(m.__file__) for m in (local,parent,parent.replay,native,local.local,
             chain,chain.control,chain.path,chain.progress))]
    return dict(id=ID,parents=list(PINS),slots=SLOTS,modes=list(local.MODES),offsets_mm=list(OFFSETS),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='All eight preceding attempts. Use each available complete third near and staged pair. '
                 'Keep the real closed start. Compare the original full lever arm, the registered terminal '
                 'fraction times seven, half the original lever, one measured cell and zero lever. '
                 'Use the same pose and clearance tests. Before accessing simulated structure lock each '
                 'feasible optical endpoint. At the latest pre-closure state or the stopped closed stage, '
                 'verify the native cutter against the original action if executed. Compare each candidate '
                 'on the same network also displaced by plus or minus 0.05 mm across the cut. Require '
                 'intact start, positive margin, exact seven central rows and no lateral loss. Rank by '
                 'number of exact nominal trials, then exact displaced trials, then listed order. '
                 'A candidate must cover every nominal trial to be eligible. No new cuts or qualification.')


def predict():
    plan = registration()
    model,limits,_ = exp.first.reach.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    for module in SOURCES:
        pin = read(HOME/module.ID/'chain/summary.json')['lock']
        batch,_,_,frames = parent.replay.verify(module,pin)
        for name in SLOTS:
            record = rows[module.ID+'/'+name] = {}
            d = read(module.OUT/name/'run.json')
            cycle = d['cycles'].get('2')
            keys = chain.tags(2)[:4]
            if not cycle or 'near' not in cycle or not all(d.get(k,{}).get('consumed') for k in keys):
                continue
            check(all(cycle['hold'][k]['timing']['functional'] and frames[name]['cycles']['2']['images'][k][
                  'result']==cycle['images'][k]['result'] for k in keys),'different optical history')
            pair = d['third']
            check(pair['accepted'] and pair['verdict']['status']=='BELOW_CERT'
                  and pair['verdict']['prefix']==5,'missing initial closure checks')
            for mode in local.MODES:
                try:
                    proof = local.prepare(d,2,batch['station'],model,limits,mode)
                    veto = chain.paired.host.Veto(None,None)
                    veto.phase = 'advance'
                    veto.last = SimpleNamespace(**pair['verdict'])
                    cap = chain.progress.reserve(veto,proof,[cycle['images'][k] for k in keys[2:]],
                                                 [d[k] for k in keys[2:]],batch['station'],model)
                except (ValueError,chain.paired.fsm.Stop) as exc:
                    record[mode] = dict(error=str(exc))
                else:
                    record[mode] = dict(proof=proof,cap=cap)
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def network(folder,r,d):
    original = read(folder/'uncut.json')
    baseline = native.base.DamageBaseline(original)
    # Recover the exact measured row-five state from the central-loss-only native checkpoint.
    before = r['checkpoints']['visual_step_3_1']
    check(before['closures']==2 and before['edges']==dict(prefix_rows=5,farthest_row_end=5,
          farthest_partial_row_end=5,newly_dead_edges=10),'invalid starting edges')
    edges = np.asarray(original,dtype=int).reshape(-1,3).copy()
    for item in edges:
        a,b = sorted(item[:2])
        if a%24==11 and a//24<5 and b-a in (1,25):
            item[2] = 0
    check(native.exact(edges,5),'unrecoverable prior topology')
    if d['closures']==2:
        check(native.exact(read(folder/'final.json'),5),'wrong stationary network')
    return baseline,edges


def assess(folder,record,runtime,model):
    r,d = read(folder/'result.json'),read(folder/'run.json')
    baseline,edges = network(folder,r,d)
    executed = d['closures']>=3
    step = d['third_arrival' if executed else 'third_settled']['steps']
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'][step-1],z['u'],z['v']
    check(not executed or (step==403 and r['checkpoints']['visual_step_3_3']['edges']==
          r['checkpoints']['visual_step_3_1']['edges']),'damage before closure')
    result = {}
    for mode,item in record.items():
        if 'error' in item:
            result[mode] = dict(error=item['error'],passed=False,robust=0)
            continue
        proof = item['proof']
        start,end = [model.pose(np.asarray(proof[k])) for k in ('q','end_q')]
        travel = chain.distance(start[:,3],end[:,3])
        check(.2<=travel<=2. and abs(travel-proof['travel_mm'])<1.e-8,'changed motion bound')
        first = native.sweep(runtime,model,start,xyz,edges)
        intact = np.array_equal(np.asarray(edges).ravel(),first)
        room = min(chain.clearance(model,end,x,v) for x in xyz[7,11:13])-.30
        origin = xyz[5,11:13].mean(0)
        aligned = all(chain.control.stage.alignment(model,p,origin,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,end))
        trials = []
        for mm in OFFSETS:
            pose = end.copy()
            pose[:,3] += .001*mm*u
            cut = native.sweep(runtime,model,pose,xyz,edges)
            observed = native.describe(cut,baseline)
            if mode=='original' and executed and mm==0.:
                check(proof['end_q']==d['cycles']['2']['proof']['end_q'] and
                      np.allclose(d['third_arrival']['q'],proof['end_q'],atol=1.e-6,rtol=0.),'changed original action')
                if d['closures']==3:
                    check(np.array_equal(cut,np.asarray(read(folder/'final.json')).ravel()),'unreproduced third cut')
                else:
                    check(native.exact(cut,7),'unreproduced third state')
            trials.append(dict(observed,offset_mm=mm,exact=bool(native.exact(cut,7))))
        ok = bool(intact and trials[0]['exact'] and aligned and room>0.)
        result[mode] = dict(executed_reference=executed,step=step,travel_mm=travel,intact=bool(intact),
                            aligned=bool(aligned),room_mm=room,tests=trials,passed=ok,
                            reduction_mm=proof.get('centering',{}).get('reduction_mm',0.),
                            robust=sum(t['exact'] for t in trials[1:]) if ok else 0)
    return result


def summarize(rows):
    check(list(rows)==[m.ID+'/'+name for m in SOURCES for name in SLOTS],'missing earlier trial')
    cases = [item for item in rows.values() if item]
    check(cases and all(list(item)==list(local.MODES) for item in cases),'missing comparison')
    for item in cases:
        for mode,record in item.items():
            if 'error' in record:
                check(not record['passed'] and not record['robust'],'unearned credit')
                continue
            outcomes = record['tests']
            check([t['offset_mm'] for t in outcomes]==list(OFFSETS) and all(
                t['exact']==(t['lost']==14 and t['prefix']==t['farthest']==t['partial']==7 and not t['off_centre'])
                for t in outcomes) and .2<=record['travel_mm']<=2. and record['passed']==bool(record['intact']
                and record['aligned'] and record['room_mm']>0. and outcomes[0]['exact'])
                and record['robust']==(sum(t['exact'] for t in outcomes[1:]) if record['passed'] else 0),
                'unverified sweep')
    ranks = {k:[sum(c[k]['passed'] for c in cases),sum(c[k]['robust'] for c in cases)] for k in local.MODES}
    winner = max(ranks,key=ranks.get)
    return dict(slots=len(rows),applicable=len(cases),ranks=ranks,chosen=winner if ranks[winner][0]==len(cases)
                else None,passed=ranks[winner][0]==len(cases),new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed prediction')
    for m in SOURCES:
        parent.replay.verify(m,read(HOME/m.ID/'chain/summary.json')['lock'])
    model,runtime = exp.first.reach.constants()[0],old.stage.native.LuaRuntime()
    with chdir(OUT):
        results = {k:assess(DATA/k,v,runtime,model) if v else {} for k,v in read(OUT/'predictions.json').items()}
    report = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
