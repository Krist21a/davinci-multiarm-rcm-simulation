"""Leave one visible row out of the active optical span. No change to any controller."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_post_hold as width
from phase4_early_wall_replay import (ROOT,HOME,DATA,load_slot,chain,TRIALS,SLOTS,lock,
                                      read,sha,emit,check)

ID = 'phase4_hold_dropout_v1'
OUT = DATA/ID
TAGS = list(chain.tags(2)+chain.tags(3)[:6])
ROWS = width.ROWS


def plan():
    sources = [Path(__file__),*[Path(m.__file__) for m in (
               width,chain,sys.modules[load_slot.__module__],sys.modules[lock.__module__])]]
    for trial in TRIALS:
        root = HOME/trial
        report = read(root/'resume/summary.json')
        check(report['slots']==4 and not report['qualification'] and
              report['physical']==sha(root/'lock.json') and report['scores']==sha(root/'resume/scores.json'),
              'changed development cohort')
        sources.extend([root/'resume/summary.json',root/'resume/scores.json',root/'lock.json'])
    return dict(id=ID,slots=SLOTS,trials=TRIALS,tags=TAGS,rows=ROWS,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        design='Retrospective after V10. Include all logged primary active hold measurements '
               'on strokes three and four, excluding the two distinct passive terminal decisions. '
               'Keep missing events. For complete measurements independently remove each of the '
               'four rows without changing observed locations. For any three rows, bound the full '
               'median over every possible fourth value. Check whether the entire interval lies '
               'inside the nominal band. This is a sensitivity test only. Score each subset on '
               'the identical physical rows. Also compare subset and complete geometry actions '
               'at that instant. Never replace a partial score by a complete one. Count changes '
               'in optical and physical verdicts, false in-band readings and lost correct readings '
               'if an interval veto were applied. Do not recommend a veto with any remaining '
               'false in-band result or additional refusals on correct in-band readings. '
               'Repeated exposures and subsets are not independent runs. No qualification credit.')


def measure(values):
    x = np.asarray(values,dtype=float)
    check(x.shape in ((3,),(4,)) and np.isfinite(x).all(),'invalid row differences')
    mid = float(np.median(x))
    mad = float(np.median(abs(x-mid)))
    return mid,width.action(mid,mad)


def envelope(values):
    """With one unknown row, the middle two order statistics have sharp extrema."""
    check(len(values)==3 and np.all(np.isfinite(values)),'need three measured rows')
    a,b,c = sorted(map(float,values))
    return [(a+b)/2.,(b+c)/2.]


def reading(rows,values):
    value,action = measure(values)
    bounds = envelope(values) if len(rows)==3 else [value,value]
    return dict(rows=rows,mm=value,action=action,bounds=bounds,
                robust=action=='in_band' and -.12<=bounds[0] and bounds[1]<=.12)


def predict_one(trial,slot):
    _,_,d,_ = load_slot(trial,slot)
    out = {}
    for cycle in d.get('cycles',{}).values():
        for k,event in cycle['hold'].items():
            if k not in TAGS:
                continue
            m = event['reply']['current']['measurement']
            rows = m['rows']
            record = out[k] = dict(ids=event['ids'],step=d[k]['steps'],pair=m['pair'],tests=[])
            if not rows:
                check(m['action']=='missing','unbound missing span')
                continue
            check(rows==sorted(set(rows)) and set(rows)<=set(ROWS) and m['pair'] in width.PAIRS,
                  'changed optical station')
            raw = np.subtract(m['ref_mm'],m['cur_mm'])
            check(len(raw)==len(rows) and measure(raw)==(m['e_out_mm'],m['action']),'changed reading')
            record['tests'].append(reading(rows,raw))
            if rows==ROWS:
                record['tests'].extend(reading([r for r in rows if r!=row],np.delete(raw,i))
                                       for i,row in enumerate(rows))
    return out


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {s+'/'+k:predict_one(s,k) for s in TRIALS for k in SLOTS}
    check(plan()==info,'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,case):
    trial,slot = key.split('/')
    folder,files,d,_ = load_slot(trial,slot)
    saved = read(HOME/trial/'resume/scores.json')[slot]['hold']
    check(set(case)==set(saved).intersection(TAGS),'lost hold')
    check(sha(folder/'support.npz')==files[slot+'/support.npz'],'changed support')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz = z['nodes']
    output = {}
    for k,item in case.items():
        check(item['ids']==saved[k]['ids'] and item['step']==d[k]['steps'],'changed exposure')
        if not item['tests']:
            check(not saved[k]['physical'],'missing scored reading')
            output[k] = []
            continue
        a,b = item['pair']
        def span(x):
            return 1000.*np.linalg.norm(x[ROWS,a]-x[ROWS,b],axis=1)
        reference = span(xyz[143])-span(xyz[item['step']-1])
        full,complete = measure(reference)
        scores = output[k] = []
        for t in item['tests']:
            value,action = measure([reference[ROWS.index(i)] for i in t['rows']])
            scores.append(dict(t,physical_mm=value,physical=action,full_mm=full,full=complete))
        first,old = scores[0],saved[k]['physical']
        check(first['physical']==old['action'] and first['action']==saved[k]['action'] and
              first['rows']==saved[k]['rows'] and first['physical_mm']==old['width_deficit_mm'] and
              first['mm']-first['physical_mm']==old['error_mm'],'different independent score')
    return output


def stats(items):
    errors = [abs(x['mm']-x['physical_mm']) for x in items]
    false = [x for x in items if x['action']=='in_band' and x['physical']!='in_band']
    missed = sum(x['action']==x['physical']=='in_band' and not x['robust'] for x in items)
    remaining = sum(x['robust'] for x in false)
    return dict(n=len(items),different_physics=sum(x['physical']!=x['full'] for x in items),
        disagreements=sum(x['physical']!=x['action'] for x in items),false_in_band=len(false),
        remaining=remaining,lost=missed,mae_mm=float(np.mean(errors)) if errors else None,
        worst_mm=max(errors,default=None))


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TRIALS for k in SLOTS],'missing attempt')
    events = [v for case in rows.values() for v in case.values()]
    primary,hidden = [],[]
    changed = 0
    for group in events:
        if not group:
            continue
        first = group[0]
        check([t['rows'] for t in group]==([ROWS]+[[j for j in ROWS if j!=i] for i in ROWS]
              if first['rows']==ROWS else [first['rows']]),'missing row deletion')
        for t in group:
            lo,hi = t['bounds']
            check(lo<=hi and t['robust']==(t['action']=='in_band' and -.12<=lo and hi<=.12)
                  and t['full']==first['full'] and t['full_mm']==first['full_mm'],'invalid interval')
        primary.append(first)
        hidden.extend(group[1:])
        changed += sum(t['action']!=first['action'] for t in group[1:])
    full = stats([v for v in primary if len(v['rows'])==4])
    partial = stats([v for v in primary if len(v['rows'])==3])
    dropped = stats(hidden)
    passes = all(s['remaining']==s['lost']==0 for s in (full,partial,dropped))
    return dict(slots=len(rows),events=len(events),missing=len(events)-len(primary),full=full,
                partial=partial,dropped=dropped,optical_changes=changed,passed=passes,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed study')
    cases = {k:grade(k,v) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(cases)
    emit(OUT/'scores.json',cases)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
