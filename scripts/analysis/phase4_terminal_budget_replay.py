"""Compare final stroke budgets at the last observed near pose, without issuing motion."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_visual_chain_v4 as exp
import phase4_chain_visible_audit as parent
import phase4_terminal_budget as local
from phase4_chain_replay import chain,old,lock
from run_phase4_visual_chain_v3 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS

ID = 'phase4_terminal_budget_v1'
OUT = DATA/ID
PINS = ('043c9b5f9532b9b8587c80f96ef8c8e752903abe2bcdc80420fe5ff92bd5b245',)
SOURCES = (exp,)
native = parent.previous.native
OFFSETS = (0.,-.05,.05)


def registration():
    for module,pin in zip(SOURCES,PINS,strict=True):
        path = HOME/module.ID/'chain'
        report = read(path/'summary.json')
        check(sha(path/'summary.json')==pin and sha(path/'lock.json')==report['lock']
              and sha(path/'scores.json')==report['scores'] and sha(path.parent/'lock.json')==report['physical'],
              'wrong parent')
    files = [Path(__file__),*(Path(m.__file__) for m in (local,parent,parent.replay,native,local.live,
             chain,chain.control,chain.path,chain.progress))]
    return dict(id=ID,parents=list(PINS),slots=SLOTS,modes=list(local.MODES),offsets_mm=list(OFFSETS),
          sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
          design='Every fourth approach with an accepted pair and two consumed near views. Use only those '
                 'observations for planning, before any change to the closed starting pose. The fourth '
                 'travel cap is the lesser of 2 mm and 9.5 mm less the reviewed upper, with a further '
                 '0.02 mm solver allowance. Compare moving the closed pose forward, splitting the excess '
                 'and shortening the endpoint, along the same nominal path. Lock all plans before using '
                 'the native frozen network at the second near view. Require intact start, tool alignment, '
                 'positive final clearance and exactly 18 lost central connections. Compare lateral shifts '
                 'of plus and minus 0.05 mm. Rank exact then displaced, then listed order. Selection requires '
                 'all applicable nominal cases. No inferred staged image, reservation, closure or authority.')


def predict():
    plan = registration()
    model,limits,protocol = exp.first.reach.constants()
    batch,_,_,frames = parent.replay.verify(exp,read(HOME/exp.ID/'chain/summary.json')['lock'])
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    for name in SLOTS:
        record = rows[exp.ID+'/'+name] = {}
        d = read(exp.OUT/name/'run.json')
        cycle = d['cycles'].get('3')
        keys = chain.tags(3)[:2]
        if not cycle or not all(d.get(k,{}).get('consumed') for k in keys):
            continue
        check(all(cycle['hold'][k]['timing']['functional'] and frames[name]['cycles']['3']['images'][k][
              'result']==cycle['images'][k]['result'] for k in keys) and d['fourth']['accepted'],
              'unverified near frames')
        for mode in local.MODES:
            try:
                value = local.plan(d,3,batch['station'],model,limits,protocol,batch['binding']['settings'],mode)
            except ValueError as exc:
                record[mode] = dict(error=str(exc))
            else:
                record[mode] = dict(candidate=value['candidates'][-1],budget=value['budget'],
                                    digests=value['digests'],clearance_mm=value['min_clearance_mm'])
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def network(folder,r,d):
    original = read(folder/'uncut.json')
    baseline = native.base.DamageBaseline(original)
    # Recover the exact measured row-seven state from the central-loss-only native checkpoint.
    before = r['checkpoints']['visual_step_4_0']
    check(before['closures']==3 and before['edges']==dict(prefix_rows=7,farthest_row_end=7,
          farthest_partial_row_end=7,newly_dead_edges=14),'invalid starting edges')
    edges = np.asarray(original,dtype=int).reshape(-1,3).copy()
    for item in edges:
        a,b = sorted(item[:2])
        if a%24==11 and a//24<7 and b-a in (1,25):
            item[2] = 0
    check(native.exact(edges,7),'unrecoverable prior topology')
    if d['closures']==3:
        check(native.exact(read(folder/'final.json'),7),'wrong stationary network')
    return baseline,edges


def assess(folder,record,runtime,model):
    r,d = read(folder/'result.json'),read(folder/'run.json')
    baseline,edges = network(folder,r,d)
    step = d['fourth_confirm']['steps']
    check(step==473 and d['fourth_confirm']['consumed'],'wrong confirmation')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'][step-1],z['u'],z['v']
    result = {}
    for mode,item in record.items():
        if 'error' in item:
            result[mode] = dict(error=item['error'],passed=False,robust=0)
            continue
        proof = item['candidate']
        start,end = [model.pose(np.asarray(proof[k])) for k in ('start_q','hypothetical_q')]
        travel = chain.distance(start[:,3],end[:,3])
        check(.2<=travel<=2. and abs(travel-proof['travel_mm'])<1.e-8,'changed motion bound')
        first = native.sweep(runtime,model,start,xyz,edges)
        intact = np.array_equal(np.asarray(edges).ravel(),first)
        room = min(chain.clearance(model,end,x,v) for x in xyz[9,11:13])-.30
        origin = xyz[7,11:13].mean(0)
        aligned = all(chain.control.stage.alignment(model,p,origin,u,v)['admissible'] and
                      old.stage.original.old.fixture.directions(model,p,u,v)['tool'] for p in (start,end))
        trials = []
        for mm in OFFSETS:
            pose = end.copy()
            pose[:,3] += .001*mm*u
            cut = native.sweep(runtime,model,pose,xyz,edges)
            observed = native.describe(cut,baseline)
            trials.append(dict(observed,offset_mm=mm,exact=bool(native.exact(cut,9))))
        ok = bool(intact and trials[0]['exact'] and aligned and room>0.)
        result[mode] = dict(step=step,travel_mm=travel,intact=bool(intact),
                            aligned=bool(aligned),room_mm=room,tests=trials,passed=ok,
                            budget=item['budget'],clearance_mm=item['clearance_mm'],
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
                t['exact']==(t['lost']==18 and t['prefix']==t['farthest']==t['partial']==9 and not t['off_centre'])
                for t in outcomes) and .2<=record['travel_mm']<record['budget']['limit_mm']<=2.
                and record['budget']['mode']==mode and record['clearance_mm']>=.40 and record['passed']==bool(record['intact']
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
