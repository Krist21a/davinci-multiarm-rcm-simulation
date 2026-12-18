"""Check the same optical choice rules also on V10's executed, exact fourth stroke."""
from contextlib import chdir
from pathlib import Path
import sys

import phase4_fourth_reserve as study
from phase4_fourth_reserve import ROOT,HOME,DATA,old,first,read,sha,emit,check,lock,MODES

ID = 'phase4_fourth_reserve_control_v1'
OUT = DATA/ID
SOURCE = HOME/study.ID
PIN = 'd19b04f767c0199affde7dfb14a86addce8122cdc93d847d3e1a81f8807eaa34'
VERSIONS = [f'phase4_visual_resume_v{i}' for i in range(8,16)]
CONTROL = VERSIONS[2]+'/probe_2_0'


def allocations():
    active = {}
    for name in VERSIONS:
        root = HOME/name
        report = read(root/'resume/summary.json')
        check(report['scores']==sha(root/'resume/scores.json') and report['physical']==sha(root/'lock.json'),
              'changed acquisition')
        count = 0
        for slot,row in read(root/'resume/scores.json').items():
            b = (row.get('final_plan') or {}).get('budget')
            if b and b['mode']=='allocated':
                active[name+'/'+slot] = b
                count += 1
        check(count==report['allocated'],'omitted activation')
    check(list(active)==[CONTROL,list(study.CASES)[-1]],'unexpected activations')
    return active


def plan():
    files = [Path(__file__),Path(study.__file__),SOURCE/'summary.json',SOURCE/'scores.json']
    for n in VERSIONS:
        files.extend([HOME/n/p for p in ('resume/scores.json','resume/summary.json','lock.json')])
    check(sha(SOURCE/'summary.json')==PIN and read(SOURCE/'summary.json')['scores']==sha(SOURCE/'scores.json')
          and read(SOURCE/'start.json')==study.plan() and
          sha(HOME/VERSIONS[2]/'resume/summary.json')=='12cb0577635198a69fa45f11b0dd577bc23efdaea3e678cb7216630342234996',
          'changed historical outcome')
    return dict(id=ID,previous=PIN,control=CONTROL,active=allocations(),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='After the two stop cases, include the one additional previous activation identified '
               'in the V8-V15 ledger. V7 was never an executed reallocation. V10 has a known exact '
               'fourth cut but failed its independent support review. Apply identical optical rules '
               'and frozen shifts. Retain both known stops and report three-case totals. '
               'Not blind or a new completion. No candidate may lose an exact nominal or displaced '
               'cut in any case; require smaller worst optical start error on every case.')


def predict():
    info = plan()
    rec = study.predict_one(CONTROL,first.reach.constants())
    folder,_,d,_ = old.load_slot(*CONTROL.split('/'))
    p = rec['proposals']['furthest']
    actual = d['cycles']['3']['near']
    check(p['fraction']==info['active'][CONTROL]['fraction'] and actual['budget']==info['active'][CONTROL]
          and p['plan']['candidates']==actual['candidates'],'different control')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',rec)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(row):
    previous = study.summarize(read(SOURCE/'scores.json'))
    check(read(SOURCE/'summary.json')==dict(previous,lock=sha(SOURCE/'lock.json'),scores=sha(SOURCE/'scores.json'))
          and row['picks']==study.choose(row['metrics']) and
          set(row['tests'])==set(map(str,row['picks'].values())),'missing allocation')
    stats = {}
    for m,i in row['picks'].items():
        r = row['tests'][str(i)]
        t = r['tests']
        check([v['offset'] for v in t]==list(map(list,old.SHIFTS)) and r['fraction']==i/32.
              and all(v['exact']==(v['lost']==18 and not v['off_centre']
                          and v['prefix']==v['farthest']==v['partial']==9) for v in t)
              and r['passed']==bool(r['intact'] and r['aligned'] and r['geometry']['ok']
                          and t[0]['exact'] and t[0]['room_mm']>0.),'wrong native outcome')
        stats[m] = dict(row['metrics'][i],fraction=i/32.,passed=r['passed'],
                        robust=sum(x['exact'] and x['room_mm']>0. for x in t[1:]))
    check(stats['furthest']['fraction']==allocations()[CONTROL]['fraction'],'changed control')
    cases = {**previous['stats'],CONTROL:stats}
    totals = {m:dict(exact=sum(v[m]['passed'] for v in cases.values()),
                     displaced=sum(v[m]['robust'] for v in cases.values()),
                     worst_start_mm=max(v[m]['start_mm'] for v in cases.values())) for m in MODES}
    eligible = [m for m in MODES[1:] if all(s[m]['passed'] and s[m]['robust']>=s['furthest']['robust']
                and s[m]['start_mm']<s['furthest']['start_mm'] for s in cases.values())]
    return dict(activations=2,unexecuted_reallocation=1,control=stats,totals=totals,eligible=eligible,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'changed choices')
    model,runtime = first.reach.constants()[0],old.old.stage.native.LuaRuntime()
    with chdir(OUT):
        row = study.assess(CONTROL,read(OUT/'predictions.json'),model,runtime)
    report = summarize(row)
    emit(OUT/'scores.json',row)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected optical seal')
        score(sys.argv[2])
