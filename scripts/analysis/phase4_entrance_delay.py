"""Allow the original observed approach duration after the last parked pair. No tool control."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

import phase4_entrance_balance_score as balance
import phase4_entrance_visibility_audit as motion
from phase4_entrance_balance_audit import (HOME,DATA,read,sha,check,emit,lock,cut,trial,entrance,
                                           source,SLOTS,ID as BASE)
from phase4_slit_entrance_audit import ROOT
from phase4_reacquire_cut import lab,ref,EXPECTED

ID = 'phase4_entrance_delay_v1'
OUT = DATA/ID
PIN = '004ddf646895ed5b0d6a70d33dddf1eae90e6827ef3427b80f09af1a5c290adc'
VISUAL = '649a43d3b7946e0e339dabc1daa6b69de1e7e5df5ee0526310970e2d3f4a0c6b'
PAIRS = ('early','late')
METHODS = ('absolute','minimum')
SAMPLES = (*ref.GATES[:6],531,532,547,548,551,566,618,619)
EXTRA = SAMPLES[-3]-ref.GATES[-3]


def clock(rows):
    count = 0
    for cohort in rows.values():
        for record in cohort.values():
            if record is None:
                continue
            r = record['observations']['rows']
            delta = [r[k]['step']-r['park_b']['step'] for k in motion.STAGES[2:]]
            check(delta==[x-516 for x in SAMPLES[6:-2]],'different observed approach')
            count += 1
    check(count==10 and EXTRA==516-484 and SAMPLES[-1]-SAMPLES[-3]==53,'different timing')
    return count


def plan(pin):
    for group,receipt in ((BASE,pin),(motion.ID,VISUAL)):
        p = HOME/group
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==receipt==sha(DATA/group/'summary.json') and
              sha(p/'scores.json')==s['scores']==sha(DATA/group/'scores.json')
              and sha(p/'lock.json')==s['lock']==sha(DATA/group/'lock.json')
              and read(p/'lock.json')==lock(DATA/group),'unverified earlier analysis')
    previous = HOME/BASE
    start = read(previous/'start.json')
    check(pin==PIN and sha(Path(balance.__file__))==read(previous/'summary.json')['scorer']
          and start['optical']==sha(HOME/entrance.ID/'lock.json')
          and start['geometry']==sha(HOME/trial.ID/'audit/lock.json')==read(HOME/entrance.ID/'start.json')['optical']
          and sha(HOME/trial.ID/'lock.json')==sha(trial.OUT/'lock.json')==
          read(HOME/trial.ID/'audit/start.json')['physical'],'different frame or pose source')
    count = clock(read(HOME/motion.ID/'scores.json'))
    files = [Path(__file__),*(Path(m.__file__) for m in (cut,lab,balance,motion,cut.earlier)),lab.LUA]
    return dict(id=ID,parent=pin,clock=VISUAL,recorded=count,offset=EXTRA,ticks=list(SAMPLES),
                methods=list(METHODS),pairs=list(PAIRS),cases=start['cases'],
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                authority=False,qualification=False,independent_trials=0,
                design='Extend the hold to permit the same nominal 50-step approach interval as '
                'ten recorded motions. Cross the two locked absolute and minimum pairs with the '
                'original 534 and extended 566 closure times. The old late comparison is retrospective. '
                'Reuse old 534 receipts and score every candidate after 566. Retain all six original '
                'support snapshots and six approach-equivalent checkpoints, both post-closure gates '
                'and the unchanged contact limits. Simulate the continued hold and terminal closure '
                'only. Do not assume near visibility, an executed approach or restart permission.')


def inputs():
    raw = read(DATA/BASE/'predictions.json')
    return {n:{k:dict(ids=v['ids'],normal=v['normal'],poses={m:v['plans'].get(m,{}).get('end_q')
            for m in METHODS}) for k,v in raw[n].items() if k in PAIRS} for n in SLOTS}


def predict(pin):
    cfg = plan(pin)
    frozen = inputs()
    check(not OUT.exists() and cfg==plan(pin),'changed source or previous projection')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',frozen)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def simulate(cfg,poses,prior):
    rows = {}
    runtime = lab.LuaRuntime()
    model = source.run.first.reach.constants()[0]
    with patch.dict(cut.WINDOWS,recovered=SAMPLES),patch.object(cut,'DELAY',cut.DELAY+EXTRA):
        for n,g in cfg['cases'].items():
            w = lab.Replay(trial.ID+'/'+n,runtime)
            control = lab.Replay(g+'/'+n,runtime)
            check(ref.initial(control,n)==prior[n]['origin'],'different mechanical origin')
            path = cut.paths(w,control)['recovered']
            extended = np.concatenate([path,np.repeat(path[-1:],EXTRA,axis=0)])
            check(len(extended)==619-353 and np.array_equal(extended[:len(path)],path)
                  and (extended[516-353:]==w.tcp[-1]).all(),'different recovery')
            row = rows[n] = dict(origin=prior[n]['origin'],input=poses[n],profiles={})
            for k in PAIRS:
                outcomes = row['profiles'][k] = {}
                for m,q in poses[n][k]['poses'].items():
                    if q is None:
                        outcomes[m] = None
                        continue
                    code = cut.blade(q,model,cut.DELAY)
                    v = cut.simulate(w,'recovered',extended,code,m)
                    status = cut.criterion('recovered',m,v)
                    outcomes[m] = dict(raw=v,grade=status)
                    print(n,k,m,v['direct'],status['joint'],flush=True)
    return rows


def summarize(rows,cfg,prior):
    check(cfg['ticks']==list(SAMPLES) and cfg['methods']==list(METHODS) and cfg['pairs']==list(PAIRS)
          and cfg['offset']==32 and not cfg['authority'] and not cfg['qualification']
          and list(rows)==list(prior)==list(SLOTS),'incorrect transfer')
    stats = {}
    with patch.dict(cut.WINDOWS,recovered=SAMPLES):
        for k in PAIRS:
            for m in METHODS:
                count = stats[k+'_'+m] = dict(tested=0,exact=0,extra=0,missing=0,alarms=0,before=0,after=0,
                                               joint=0,won=0,lost=0,joint_local=0)
                for n,r in rows.items():
                    x = r['profiles'][k][m]
                    old = prior[n]['profiles'][k][m]
                    a,b = r['input'][k],prior[n]['input'][k]
                    q = a['poses'][m]
                    check(a['ids']==b['ids'] and a['normal']==b['normal'] and r['origin']==prior[n]['origin']
                          and q==b['plans'].get(m,{}).get('end_q') and
                          (q is None)==(x is None)==(old is None),'changed proposal or refusal')
                    if x is None:
                        continue
                    v,s = x['raw'],x['grade']
                    check(s==cut.criterion('recovered',m,v) and all(v['frames'][str(t)]==
                          old['raw']['frames'][str(t)] for t in SAMPLES[:6]),'unmatched prefix or score')
                    count['tested'] += 1
                    for z,vote in s.items():
                        count[z] += int(vote)
                    count['extra'] += int(any(e not in EXPECTED for e in v['dead']))
                    count['missing'] += int(any(e not in v['dead'] for e in EXPECTED))
                    count['alarms'] += int(bool(v['alarms']))
                    count['won'] += int(s['joint'] and not old['grade']['joint'])
                    count['lost'] += int(not s['joint'] and old['grade']['joint'])
                    count['joint_local'] += int(s['joint'] and a['normal'] and r['input']['early']['normal'])
    return dict(cases=len(rows),profiles=sum(x['tested'] for x in stats.values()),results=stats,
                origins=len({r['origin'] for r in rows.values()}),authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(OUT/'start.json')
    raw = read(OUT/'predictions.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==plan(cfg['parent'])
              and raw==inputs() and not (OUT/'scores.json').exists(),'changed recording or duplicate grade')
        return read(HOME/BASE/'scores.json')
    prior = verify()
    rows = simulate(cfg,raw,prior)
    report = summarize(rows,cfg,prior)
    check(verify()==prior,'changed receipts')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
