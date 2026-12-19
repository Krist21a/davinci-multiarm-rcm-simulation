"""After optical lock only. Does ideal material width call for pulling on the same frames?"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
import run_phase4_side_crossover_v1 as experiment
from run_phase4_side_crossover_v1 import HOME,DATA,ROOT,SLOTS,read,sha,emit,check,previous
import phase4_side_crossover_audit as audit
import phase4_post_hold as physical
import phase4_aperture_response as geometry
import s2b_m6a_policy as policy

ID = 'phase4_side_span_v1'
OUT = DATA/ID
MODULES = (previous,experiment)
SPANS = dict(outer=[1,22],left=[1,14],right=[9,22])
TIMES = ('home','inward','intermediate','last')


def plan():
    check(list(SPANS.values())==physical.PAIRS and physical.ROWS==[4,5,6,7]
          and sha(previous.SPEC)==previous.PIN and sha(experiment.SPEC)==experiment.PIN,
          'unexpected widths or acquisition')
    paths = [Path(__file__)]+[Path(m.__file__) for m in
        (*MODULES,audit,physical,geometry,policy)]+[m.SPEC for m in MODULES]
    return dict(id=ID,source=[m.ID for m in MODULES],times=list(TIMES),spans=SPANS,slots=list(SLOTS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Mechanical diagnostic, never feed to the optical worker. Use only verified '
               'episodes, report missing rows. At the original home, peak, next and final images '
               'in both unilateral studies evaluate the original direct loaded to current distance '
               'on precisely the rows and columns of each second park HD decision. Compare ideal '
               'versions of all three allowed spans on the same rows and also the full outer '
               'width on all four rows. Keep the original 0.12 and MAD 0.15 mm gates. '
               'For each side record pull calls at peak and after full and incomplete returns. '
               'Compare ideal original span vs whole outer and count both directions of disagreement. '
               'Also score naive use of shaft state alone to request a pull at every displaced '
               'or partial report, without sending it. Count all false pulls, missed pulls and '
               'true calls per method on the new crossover. Preserve repeated mechanical states '
               'in denominators and report their number. Neither material width nor shaft '
               'motion alone is a new permission, slip or force evidence.')


def measure(x,y,rows,pair):
    v = geometry.width(x,y,rows,*pair)
    check(np.isfinite([v['mm'],v['mad']]).all() and
          v['action']==policy.expected_action(v['mm'],v['mad']),'changed width gate')
    return v


def assess(module,key,files,row):
    if not row['verified']:
        return []
    folder = module.OUT/key
    check(all(sha(folder/name)==files[key+'/'+name] for name in ('support.npz','run.json')),
          'changed material history')
    log = read(folder/'run.json')
    m = log['hold']['second_park']['reply']['current']['measurement']
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes = z['nodes']
    x = nodes[143]
    grade = physical.grade(m,x,nodes[352])
    check(grade==row['hold']['second_park']['physical'] and
          [r['tick'] for r in row['field']['shots']]==list(module.live.TICKS),'different reference')
    source = next(k for k,pair in SPANS.items() if pair==m['pair'])
    active,_,end = module.live.ORDERS[SLOTS.index(key)] if module==experiment else (
        module.live.ORDERS[SLOTS.index(key)][0],3,6)
    result = []
    for n,(phase,t) in enumerate(zip(TIMES,module.live.TICKS[1:],strict=True)):
        y = nodes[t-1]
        spans = {k:measure(x,y,m['rows'],v) for k,v in SPANS.items()}
        direct = spans[source]
        outer = measure(x,y,physical.ROWS,SPANS['outer'])
        state = sha256(x.tobytes()+y.tobytes()).hexdigest()
        labels = {}
        if n and module==experiment:
            event = row['field']['passive'][n-1]
            check(event['tick']==t and row['field']['reproduced'][n-1],'no causal decision')
            labels = {k:audit.decision(event['assessments'][-1],k) for k in audit.reader.METHODS}
        result.append(dict(phase=phase,tick=t,side=audit.eye.SIDES[active],full=end==6,history=state,
            rows=m['rows'],selected=source,spans=spans,outer=outer,labels=labels,
            direct=direct['action'],whole=outer['action']))
    return result


def contingency(actual,suggested):
    check(len(actual)==len(suggested),'missing comparisons')
    cells = Counter((ref=='would_pull',v) for ref,v in zip(actual,suggested,strict=True))
    return dict(n=len(actual),correct_pull=cells[True,True],false_pull=cells[False,True],
                missed_pull=cells[True,False],correct_no_pull=cells[False,False])


def group(items):
    return dict(n=len(items),unique=len({r['history'] for r in items}),
        direct=dict(Counter(r['direct'] for r in items)),whole=dict(Counter(r['whole'] for r in items)),
        selected=dict(Counter(r['selected'] for r in items)),
        disagreement=sum(r['direct']!=r['whole'] for r in items),
        cross=contingency([r['whole'] for r in items],[r['direct']=='would_pull' for r in items]))


def summarize(rows):
    check(list(rows)==[m.ID for m in MODULES] and all(list(v)==list(SLOTS) for v in rows.values()),
          'missing conditions')
    all_rows = []
    for module in MODULES:
        for k,path in rows[module.ID].items():
            if not path:
                continue
            check([r['phase'] for r in path]==list(TIMES) and [r['tick'] for r in path]==list(module.live.TICKS[1:]),
                  'incorrect series')
            for r in path:
                check(r['side']==audit.eye.SIDES[module.live.ORDERS[SLOTS.index(k)][0]]
                      and r['direct']==r['spans'][r['selected']]['action'] and r['whole']==r['outer']['action']
                      and all(v['action']==policy.expected_action(v['mm'],v['mad'])
                              for v in [*r['spans'].values(),r['outer']]),'changed action')
            all_rows.extend(path)
    paired = [r for r in all_rows if r['labels']]
    methods = {}
    for k in audit.reader.METHODS:
        attempts = [r['labels'][k] in ('displaced','partial') for r in paired]
        methods[k] = {col:contingency([r[col] for r in paired],attempts) for col in ('direct','whole')}
    return dict(overall=group(all_rows),peak={side:group([r for r in all_rows if r['side']==side
        and r['phase']=='inward']) for side in audit.eye.SIDES},
        by_stage={p:group([r for r in all_rows if r['phase']==p]) for p in TIMES},
        completed=group([r for r in all_rows if r['full'] and r['phase']=='last']),
        incomplete=group([r for r in all_rows if not r['full'] and r['phase']=='last']),
        naive=methods,new_trials=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'start.json')==pin and read(OUT/'start.json')==plan(),'different assessment')
    rows,parents = {},{}
    for module in MODULES:
        p = HOME/module.ID
        original = read(p/'field/summary.json')
        parents[module.ID] = sha(p/'field/summary.json')
        check(parents[module.ID]==sha(module.OUT/'field/summary.json')
              and original['scores']==sha(p/'field/scores.json') and original['physical']==sha(p/'lock.json')
              ==sha(module.OUT/'lock.json'),'wrong acquisition')
        records,files = read(p/'field/scores.json'),read(p/'lock.json')
        rows[module.ID] = {key:assess(module,key,files,records[key]) for key in SLOTS}
    result = summarize(rows)
    check(not (OUT/'scores.json').exists() and read(OUT/'start.json')==plan(),'changed comparison')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,parents=parents,protocol=pin,scores=sha(OUT/'scores.json')))
    print(result['overall'],result['peak'],result['naive'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --register or --score PROTOCOL')
        score(sys.argv[2])
