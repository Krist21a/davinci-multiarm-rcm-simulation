"""Blind the optical selector to subsequent readings and outcomes. Retrospective study only."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_second_select as policy
import phase4_second_transfer_check as transfer
from phase4_second_transfer_check import ROOT,HOME,DATA,SLOTS,first,read,sha,emit,check,replay,joint

ID = 'phase4_second_select_v1'
OUT = DATA/ID
STUDIES = joint.STUDIES+['phase4_visual_resume_v5','phase4_visual_resume_v6']
PINS = joint.PINS+('90934119b5a093660df3db25870673dc2d2a92abb65503024e3d5842bd83b22e','b475b758515ce45376f1d3273ff8466355a3c54bceaf91aa8bdd940382d73afc')
MODES = policy.MODES


def registration():
    for study,pin in zip(STUDIES,PINS,strict=True):
        root = HOME/study
        path = root/('resume' if 'resume' in study else 'chain')
        report = read(path/'summary.json')
        check(sha(path/'summary.json')==pin and sha(path/'scores.json')==report['scores']
              and sha(root/'lock.json')==report['physical'],'changed comparison')
    fit = HOME/'phase4_current_surface_v5/fit.json'
    prior = HOME/transfer.ID/'summary.json'
    check(sha(prior)=='8ed1c32ca88713c87774c2cf615f0790d0edbc4c72c0493dd2a8ba4300ce0a39'
          and read(fit)['metal']['bias_mm']==policy.METAL_MM,'unbound metal datum')
    files = [Path(__file__),Path(policy.__file__),Path(transfer.__file__),Path(joint.__file__),
             Path(policy.candidate.__file__),Path(policy.path.__file__),joint.native.initial.TISSUE,fit,prior]
    return dict(id=ID,studies=STUDIES,pins=list(PINS),slots=SLOTS,modes=list(MODES),metal_mm=policy.METAL_MM,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Exploratory after V6 transfer. Use every complete staged pair of 36 attempts, including '
               'stops before opening. Compare always relative, always length, mean and both. In the '
               'latter two, require two positive signed pre-adjustment metal residuals with mean or '
               'minimum above the previously calibrated V6 metal offset. No fixture, later exposure or '
               'structural input to selection. Seal both optically solved segments and all selections. '
               'Only then replay the final two placement vetoes with translated stationary errors, '
               'and at every real second arrival evaluate the native sweep. Reproduce executed segments. '
               'Report every missing arrival separately. Rank simultaneous successes, then staged '
               'successes, then fewer adjustments. Require all arrivals correct, including every earlier '
               'partial, no lost original joint pass and no new estimated staged refusal before a fresh trial. '
               'These are reused data and translated residuals, not evidence of new live motion.')


def predict_one(study,slot,constants):
    f,_,d,station = joint.prior.load_slot(study,slot)
    if not all(d.get(k,{}).get('consumed') for k in ('staged','staged_confirm')):
        check(d['closures']<2,'missing stage')
        return {}
    frames = [d['landmarks'][k] for k in joint.KEYS]
    rows = [d[k] for k in joint.KEYS]
    args = (d['observations']['settled'],d['continuation']['plan'],frames,rows,
            station,*constants,read(f.parent/'registration.json')['binding']['settings'])
    choices = {m:policy.decision(frames,rows,station,constants[0],m) for m in MODES}
    plans = {}
    for mode in MODES[:2]:
        def planner(*inputs):
            return policy.candidate.propose(*inputs,mode)
        with patch.object(policy.candidate.current,'proposal',planner):
            proposal = policy.candidate.current.closed(*args)
        p = proposal['choice']
        check(p['sources'][1:]==choices[mode]['ids'],'changed optical input')
        plans[mode] = dict(candidate=p,gap=proposal['min_clearance_mm'])
    for mode in MODES[2:]:
        p = policy.propose(args[0],*args[2:],mode)
        check(p.pop('selection')==choices[mode] and p==plans[choices[mode]['method']]['candidate'],
              'different policy segment')
    return dict(plans=plans,choices=choices)


def predict():
    info = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    constants = first.reach.constants()
    rows = {s+'/'+k:predict_one(s,k,constants) for s in STUDIES for k in SLOTS}
    check(info==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,record,model,runtime):
    study,slot = key.split('/')
    folder,_,d,station = joint.prior.load_slot(study,slot)
    mode = 'length' if study=='phase4_visual_resume_v5' else 'original'
    plans = record['plans']
    check(plans[mode]['candidate']==d['adjustment']['proposal']['choice'],'different original proposal')
    staged = {k:transfer.staged(d,station,model,p['candidate']) for k,p in plans.items()}
    arrived = d['closures']>=2
    check(arrived==all(x['admissible'] for x in staged[mode]),'missed actual staged decision')
    scores = {}
    if arrived:
        evidence = joint.assess(folder,plans,runtime,model)
        for method,item in evidence['results'].items():
            t = item['tests'][0]
            if method==mode:
                check(evidence['actual']==dict(prefix_rows=t['prefix'],farthest_row_end=t['farthest'],
                      farthest_partial_row_end=t['partial'],newly_dead_edges=t['lost']),'different closure')
            scores[method] = dict(test=t,intact=item['intact'],aligned=item['aligned'],passed=item['passed'],
                                  travel_mm=item['travel_mm'],closed_mm=item['closed_mm'],gap_mm=item['gap_mm'])
    return dict(choices=record['choices'],staged=staged,executed=mode,scores=scores)


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in STUDIES for k in SLOTS],'incomplete study')
    stats = {m:dict(adjustments=0,staged=0,exact=0,both=0,lost=0,new_refusals=0) for m in MODES}
    shots = arrived = 0
    for case in rows.values():
        if not case:
            continue
        shots += 1
        scores = case['scores']
        arrived += int(bool(scores))
        check(list(case['staged'])==list(MODES[:2]) and list(case['choices'])==list(MODES)
              and (not scores or list(scores)==list(MODES[:2])),'incomplete methods')
        ready = {}
        for k,views in case['staged'].items():
            check(len(views)==len(set(x['digest'] for x in views))==2,'missing staged pair')
            ready[k] = all(x['admissible'] for x in views)
            if scores:
                r = scores[k]
                t = r['test']
                check(r['passed']==bool(t['exact'] and t['room_mm']>0. and r['aligned'] and r['intact'])
                      and t['exact']==(t['prefix']==t['partial']==t['farthest']==5 and t['lost']==10
                      and not t['off_centre']) and .2<=r['travel_mm']<=2. and r['closed_mm']<=.40
                      and r['gap_mm']>=.40,'unverified sweep')
        check(ready[case['executed']]==bool(scores),'wrong observed outcome')
        base = case['choices']['original']
        for name,v in case['choices'].items():
            check(v['mode']==name and len(set(v['ids']))==2 and v['ids']==base['ids']
                  and v['metal_mm']==policy.METAL_MM and v['errors_mm']==base['errors_mm']
                  and v['method']==policy.select(v['errors_mm'],name),'changed selector')
            k = v['method']
            value = stats[name]
            value['adjustments'] += int(k=='length')
            value['staged'] += int(ready[k])
            value['new_refusals'] += int(ready['original'] and not ready[k])
            if scores:
                value['exact'] += int(scores[k]['passed'])
                both = scores[k]['passed'] and ready[k]
                value['both'] += int(both)
                value['lost'] += int(scores['original']['passed'] and ready['original'] and not both)
    rank = lambda m:(stats[m]['both'],stats[m]['staged'],-stats[m]['adjustments'])
    winner = max(MODES,key=rank)
    best = stats[winner]
    passed = (shots==34 and arrived==33 and winner in MODES[2:] and best['both']==arrived
              and not best['new_refusals'] and not best['lost'])
    return dict(slots=len(rows),placements=shots,arrivals=arrived,stats=stats,chosen=winner if passed else None,
                passed=passed,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    runtime,model = joint.old.stage.native.LuaRuntime(),first.reach.constants()[0]
    with chdir(OUT),patch.object(joint,'OFFSETS',[[0.,0.]]):
        results = {k:grade(k,v,model,runtime) if v else {} for k,v in read(OUT/'predictions.json').items()}
    summary = summarize(results)
    emit(OUT/'scores.json',results)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
