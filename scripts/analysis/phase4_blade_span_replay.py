"""Compare whole-span transverse registration before a fresh closed placement, with no new motion."""
from contextlib import chdir
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_terminal_centre_replay as parent
from phase4_terminal_centre_replay import (ROOT,HOME,DATA,exp,read,sha,emit,check,SLOTS,SOURCES,
                                           chain,old,native,lock,source,OFFSETS)
import phase4_blade_span as local

ID = 'phase4_blade_span_v1'
OUT = DATA/ID


def registration():
    plan = parent.registration()
    control = HOME/parent.ID/'summary.json'
    check(sha(control)=='78c3214d5ae01ff47d38955b9f12a2f3ea800d33f0e36d4baf4cc1ceb10bf67c' and not read(control)['passed'],'different comparison')
    files = (Path(__file__),Path(local.__file__),control,Path(local.budget.__file__),Path(local.baseline.__file__))
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(plan,id=ID,modes=list(local.MODES),
        design='All 12 original slots before any fourth closed adjustment. Include both consumed near '
               'images after an accepted seven-row return. Compare the V9 planner and three transverse '
               'references in the registered camera frame: the absolute current pair, the intact '
               'centreline and the midpoint between both. Preserve the lever based on the whole slit '
               'and measure both ends of the blade. Recompute each with split or closed restaging '
               'under the actual advance limit. Retain the joint fallback on the original failure only. '
               'Seal predictions and all refusals before scoring at the second near instant with the '
               'native sweep. Require alignment, intact start, positive margin, 18 exact central losses. '
               'Rank exact cases, then exact displaced cases at +/-0.05 mm, then listed order. Select '
               'only when all applicable nominal cases pass. No assumptions about later stages or DONE.')


def predict():
    plan = registration()
    model,limits,protocol = exp.first.reach.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    for module in SOURCES:
        batch,frames = source(module)
        for name in SLOTS:
            record = rows[module.ID+'/'+name] = {}
            d = read(module.OUT/name/'run.json')
            cycle = d['cycles'].get('3')
            keys = chain.tags(3)[:2]
            if not cycle or not all(d.get(k,{}).get('consumed') for k in keys):
                continue
            check(all(cycle['hold'][k]['timing']['functional'] and frames[name]['cycles']['3']['images'][k][
                  'result']==cycle['images'][k]['result'] for k in keys) and d['fourth']['accepted'],
                  'unverified near frames')
            # No later staged frames, original plan, mount identifiers or structure in the planner input.
            inputs = {k:d[k] for k in keys}
            inputs['cycles'] = {'3':dict(approach=cycle['approach'],images={k:cycle['images'][k] for k in keys})}
            inputs.update(observations=dict(settled=d['observations']['settled']),fourth=d['fourth'])
            for mode in local.MODES:
                try:
                    value = local.propose(inputs,3,batch['station'],model,limits,protocol,
                                          batch['binding']['settings'],mode)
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
    check(step==(479 if folder.parent==exp.OUT else 473) and d['fourth_confirm']['consumed'],'wrong confirmation')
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
                            span=proof.get('span'),basis=proof['basis'],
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
            span = record['span']
            if mode=='original':
                check(span is None,'baseline modified')
            else:
                check(span['datum']==mode.split('_')[0] and len(set(span['digests']))==3
                      and span['entrance_mm']<0.<min(span['distal_mm']) and 3.<span['span_mm']<9.5
                      and abs(span['correction_mm'])<=.30,'unbound optical datum')
            expected = 'restage' if record['basis']=='joint' else 'split' if mode=='original' else mode.split('_')[1]
            outcomes = record['tests']
            check([t['offset_mm'] for t in outcomes]==list(OFFSETS) and all(
                t['exact']==(t['lost']==18 and t['prefix']==t['farthest']==t['partial']==9 and not t['off_centre'])
                for t in outcomes) and .2<=record['travel_mm']<record['budget']['limit_mm']<=2.
                and record['budget']['mode']==expected and record['clearance_mm']>=.40 and record['passed']==bool(record['intact']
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
        source(m)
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
