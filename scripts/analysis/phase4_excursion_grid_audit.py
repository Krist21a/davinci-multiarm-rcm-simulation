"""Test optical history on known images, then challenge it on unseen native PBD endpoints."""
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_excursion_grid as eye
import phase4_centre_bounds_audit as field
import phase4_partial_burst_audit as native
from phase4_centre_bounds_audit import profile,trial,HOME,ROOT,DATA,read,sha,check,emit,lock

ID = 'phase4_excursion_grid_v1'
OUT = DATA/ID
PIN = '5ddca807f6f84747684d458b7091c498adb6fff52bece6b89184e93b9983eb83'
PINS = {field.ID:PIN,profile.ID:'c2c0581f1e0174ed2ed091129ad9fcc95a4f74ac50fd0d30c42d28dfd7fd9b18',
        trial.ID+'/audit':'2919b7152835222e3ffe215776c51e2130bf94238561910a9427928667092a9e'}
GRID = (100,150,200,250,300)
TIMES = (465,484,485)
STARTS = ((354,366,374,382,383),(414,415,440,465,478,485,486),(414,415,440,465,484,485))


def plan():
    for name,digest in PINS.items():
        f,p = DATA/name,HOME/name
        check(sha(p/'summary.json')==digest==sha(f/'summary.json') and
              sha(f/'lock.json')==read(p/'summary.json')['lock']==sha(p/'lock.json')
              and read(p/'lock.json')==lock(f),'different prediction archive')
    files = [Path(__file__),native.lab.LUA,*(Path(m.__file__) for m in
             (eye,field,field.eye,native,native.lab,native.lab.policy,native.lab.specimen)),
             *(ROOT/'scripts/vision'/f for f in ('phase4_return_memory.py','phase4_left_motion.py',
               'phase4_transverse_observer.py')),ROOT/'scripts/analysis/phase4_pull_cadence.py']
    return dict(id=ID,parents=PINS,steps_um=list(GRID),times=list(TIMES),prefixes=[list(x) for x in STARTS],
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},physics=native.lab.PHYSICS,
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective: five false quiet and one false contraction are already known. '
        'Check the existing outward excursion veto and additionally restrict both-field votes '
        'to observed bilateral returns from one earlier contraction. Do not complete missing '
        'prefixes. Count all frames including duplicates, and count distinct physical states. '
        'Keep V4 separate. Prospective mechanical stress only: for every V4 case observed at 465 '
        'freeze endpoint estimates by subtracting all 25 paired distances 100 through 300 um '
        'at 50 um spacing from the optical readings. Predictions precede new native PBD replay. '
        'No extrapolated image, execution or authority. Reproduce nodes and contacts to 465. '
        'Use nine pairs of two ticks, then two static observations. Score a vote as correct only '
        'with all three spans agreeing twice, count alarms as failed votes. Report nominal 300/300 '
        'alongside new pairs. A hypothesis needs zero errors, positive hits and no contact alarms '
        'across both historical and mechanical comparisons to warrant new image tests. '
        'Report coverage loss and no independent trial credit.')


def predict_rows(images,measurements):
    by_key = {}
    seq,proposals = [],{}
    for r,z in zip(images,measurements,strict=True):
        key = r['group'],r['slot']
        ticks,series,used = by_key.setdefault(key,([],[],set()))
        check((not ticks or ticks[-1]<r['tick']) and tuple(r['pair']) not in used and
              not z['estimate']['authority'] and r['result']['parts']==z['right'],'incorrect image sequence')
        ticks.append(r['tick'])
        used.add(tuple(r['pair']))
        series.append((z['left'],z['right']))
        valid = any(tuple(ticks)==p[:len(ticks)] for p in STARTS)
        answer = eye.classify(series if valid else [(None,None),series[-1]])
        check(all(answer['votes'][k]==z['estimate']['votes'][k] for k in ('separate','both')),
              'changed prior estimate')
        seq.append(dict(prefix=valid,**answer))
        if r['group']==trial.ID and r['tick']==465:
            check(valid and len(series)==4 and r['slot'] not in proposals,'incomplete or repeated origin')
            proposals[r['slot']] = [dict(um=list(t),**eye.forecast(series,t)) for t in product(GRID,repeat=2)]
    check(len(proposals)==3,'lost V4 input')
    return dict(frames=seq,proposals=proposals)


def forecasts():
    return predict_rows(read(profile.OUT/'predictions.json')['rows'],read(field.OUT/'predictions.json')['rows'])


def predict(pin):
    check(pin==PIN,'wrong protocol')
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',forecasts())
    check(cfg==plan(),'changed source')
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def path(w,travel,unused):
    check(len(w.tcp)>=465 and len(travel)==2 and all(x in GRID for x in travel),'invalid hypothetical path')
    tail = np.repeat(w.tcp[464:465],20,axis=0)
    for k in range(9):
        d = np.asarray(travel)*1.e-6*(k+1)/9.
        tail[k*2:,:,:,3] = w.tcp[464,:,:,3]+np.outer(d*[-1.,1.],w.u)
    check(np.array_equal(tail[-3],tail[-1]),'not a stationary pair')
    return np.concatenate((w.tcp[353:465],tail))


def counts(pairs):
    out = {}
    for k in eye.MODES:
        out[k] = {}
        for vote in (eye.PULL,eye.NORMAL):
            hits,errors,miss = [],[],0
            for a,labels,key in pairs:
                correct = bool(labels) and all(v==vote for v in labels)
                if a['votes'][k]==vote:
                    (hits if correct else errors).append(key)
                elif correct:
                    miss += 1
            out[k][vote] = dict(hit=len(hits),false=len(errors),miss=miss,
                distinct=len(set(hits)),wrong_distinct=len(set(errors)))
    return dict(n=len(pairs),methods=out)


def summarize(raw,optical,tables,observed):
    check(raw==predict_rows(optical['rows'],read(HOME/field.ID/'scores.json')['rows']) and
          list(tables)==list(raw['proposals']),'unmatched prediction')
    historic,v4,grid,control,new = [],[],[],[],[]
    alarms = 0
    for a,r,t in zip(raw['frames'],optical['rows'],optical['truth'],strict=True):
        v = a,t['labels'],t['state']
        historic.append(v)
        if r['group']==trial.ID:
            v4.append(v)
    for n,seq in tables.items():
        check(observed[n]['verified'],'unverified original')
        for x,a in zip(seq,raw['proposals'][n],strict=True):
            check(a['um']==x['um'] and x['prefix_error_mm']<1.e-6 and not a['authority'] and
                  list(x['frames'])==[str(t) for t in TIMES if t<=x['end']] and
                  all(abs(v['mm']-observed[n]['spans']['465'][k]['mm'])<1.e-6
                      for k,v in x['frames']['465'].items()),'different replay')
            alarms += int(bool(x['alarms']))
            labels = []
            if not x['alarms']:
                check(x['end']==485 and x['max_slip_mm']<.15 and x['min_kept']>=3 and x['min_deep']>=2,
                      'unreported alarm')
                labels = [v['action'] for t in ('484','485') for v in x['frames'][t].values()]
            item = a,labels,(n,*a['um'])
            grid.append(item)
            (control if a['um']==[300,300] else new).append(item)
    sets = {k:counts(v) for k,v in zip(('images','v4','grid','equal300','alternatives'),
            (historic,v4,grid,control,new),strict=True)}
    screen = {k:{vote:not alarms and all(z['hit']>0 and not z['false'] for z in
              (sets[g]['methods'][k][vote] for g in ('images','grid')))
              for vote in (eye.PULL,eye.NORMAL)} for k in eye.MODES}
    return dict(results=sets,alarms=alarms,screen=screen,authority=False,qualification=False,independent_trials=0)


def score(pin):
    raw = read(OUT/'predictions.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and
              read(OUT/'start.json')==plan() and raw==forecasts() and not (OUT/'scores.json').exists(),
              'different protocol')
        for name in PINS:
            p = HOME/name
            check(sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(DATA/name/'scores.json'),
                  'different observations')
    verify()
    tables = {}
    runtime = native.lab.LuaRuntime()
    with patch.multiple(native,trajectory=path,TIMES=TIMES):
        for n,items in raw['proposals'].items():
            w = native.lab.Replay(trial.ID+'/'+n,runtime)
            tables[n] = [dict(um=a['um'],**native.simulate(w,a['um'],None)) for a in items]
            print(n,len(tables[n]),flush=True)
    result = summarize(raw,read(HOME/profile.ID/'scores.json'),tables,read(HOME/trial.ID/'audit/scores.json'))
    verify()
    emit(OUT/'scores.json',dict(raw,tables=tables))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
