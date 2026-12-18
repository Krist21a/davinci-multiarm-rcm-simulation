"""Do reduced optical requests end closer to neutral on a measured bilateral movement prefix?"""
from pathlib import Path
import sys

import numpy as np

import phase4_transverse_hold as prior
from phase4_transverse_hold import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,physical
import run_phase4_relax_probe_v9 as trial

ID = 'phase4_recovery_response_v1'
OUT = DATA/ID
PIN = '621a0b6e4a31250cb8f682de6a8c65b39c0c7a71a9383f0df08bd847fe6e18c8'
MODES = ('baseline','unity','secant')
PAIRS = {'left':(1,14),'right':(9,22),'outer':(1,22)}


def plan():
    p = HOME/trial.ID
    s = read(p/'recovery/summary.json')
    check(sha(p/'recovery/summary.json')==PIN and s['physical']==sha(p/'lock.json')
          and s['lock']==sha(p/'recovery/lock.json') and s['scores']==sha(p/'recovery/scores.json')
          and sha(p/'registration.json')==read(p/'lock.json')['registration.json'],'changed rehearsal')
    return dict(id=ID,source=sha(Path(__file__)),trial=PIN,scorer=sha(Path(physical.__file__)),
                modes=list(MODES),pairs={k:list(v) for k,v in PAIRS.items()},
        design='Exploratory one-update comparison on V9 only, including all observations and refusals. '
               'At each actual pull, compare the frozen gain 1.5, unity, and an inverse secant from the '
               'previous consumed visual deficit and own previous request. Never exceed the original '
               'request. Map down to a complete recorded motor prefix, no interpolation. Seal choices '
               'before loading material records. Score all-row spans at actual readbacks and measure '
               'the envelope of prefixes with all three spans in band. A matched earlier prefix '
               'cannot establish a hypothetical later measurement, stability, or closed-loop success. '
               'Never apply a new request or waive a veto. No qualification.')


def requests(value,last):
    check(np.isfinite(value) and value>.12,'not a pull')
    gain = 1.5
    if last is not None:
        previous,travel = last
        check(np.isfinite(last).all() and previous>.12 and 0.<travel<=.6+1.e-12,'bad previous request')
        if previous-value>.12:
            gain = min(1.5,travel/(previous-value))
    return dict(baseline=1.5*value,unity=value,secant=gain*value)


def choose(event,last,used):
    reply = event['reply']['current']
    m = reply['measurement']
    hd = reply['baseline']['measurement']
    optical = reply['transverse']['result']['guarded']
    record = dict(action=m['action'],value=m['e_out_mm'],hd=hd['e_out_mm'],
                  transverse=optical['e_out_mm'],digest=event['ids'][1])
    if m['action']!='would_pull':
        return record
    check(m==optical and hd['action']=='missing' and 0.<=used<1.5,'changed pull evidence')
    raw = requests(m['e_out_mm'],last)
    cap = min(.6,1.5-used)
    record['requests'] = {k:min(v,cap) for k,v in raw.items()}
    return record


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    p = trial.OUT/'recovery'
    check(sha(p/'lock.json')==sha(HOME/trial.ID/'recovery/lock.json')
          and read(p/'lock.json')==lock(p),'unsealed vision')
    raw = read(p/'predictions.json')
    check(list(raw)==list(SLOTS),'lost slot')
    records = {}
    for key,observations in raw.items():
        items = records[key] = {}
        last,used = None,0.
        for tag,event in observations.items():
            item = items[tag] = choose(event,last,used)
            if 'requests' in item:
                last = item['value'],item['requests']['baseline']
                used += last[1]
            else:
                last = None
    check(spec==plan(),'changed sources')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def spans(initial,current):
    check(initial.shape==current.shape==(14,24,3) and np.isfinite([initial,current]).all(),
          'wrong material history')
    out = {}
    for k,(a,b) in PAIRS.items():
        x,y = [1000.*np.linalg.norm(v[4:8,a]-v[4:8,b],axis=1) for v in (initial,current)]
        mm = float(np.median(x-y))
        mad = float(np.median(abs(x-y-mm)))
        out[k] = dict(mm=mm,mad=mad,action=physical.action(mm,mad))
    out['neutral'] = all(v['action']=='in_band' for v in out.values())
    return out


def prefix(positions,target):
    check(positions[0]==0. and np.isfinite(positions).all() and (np.diff(positions)>0.).all()
          and 0.<target<=positions[-1]+1.e-9,'invalid movement prefix')
    return max(i for i,x in enumerate(positions) if x<=target+1.e-9)


def grade(raw):
    original = read(HOME/trial.ID/'recovery/scores.json')
    files = read(HOME/trial.ID/'lock.json')
    check(list(raw)==list(original)==list(SLOTS),'different trajectories')
    rows = {}
    for slot,records in raw.items():
        rec = original[slot]['recovery']
        shots = rec['shots']
        row = rows[slot] = {}
        check(list(records)==['recovery_'+str(i) for i in range(len(shots))],'missing observation')
        if not shots:
            continue
        p = trial.OUT/slot
        for name in ('run.json','support.npz'):
            check(sha(p/name)==files[slot+'/'+name],'changed material history')
        d = read(p/'run.json')
        with np.load(p/'support.npz',allow_pickle=False) as f:
            nodes = f['nodes']
        for i,(tag,item) in enumerate(records.items()):
            shot = shots[i]
            start = shot['tick']
            check(item['value']==shot['measured']['e_out_mm'] and item['action']==shot['measured']['action']
                  and item['digest']==d[tag]['event']['ids'][1] and start==d[tag]['before']['tick'],
                  'changed optical decision')
            state = spans(nodes[143],nodes[start-1])
            check(state['outer']['mm']==shot['physical']['outer_mm'],'changed full span')
            entry = row[tag] = dict(tick=start,optical=item,observed=state)
            if 'requests' not in item:
                check(not shot.get('decision',{}).get('requested_m'),'missing command')
                continue
            check(shot['consumed'] and abs(shot['decision']['requested_m']*1000.
                  -item['requests']['baseline'])<1.e-9,'different motor budget')
            end = shots[i+1]['tick']-1
            inc = [v for v in rec['increments'] if start<=v['start']<end]
            check(len(inc)==end-start and len(inc)%2==0 and len(inc)>0,'incomplete prefix')
            travel = [0.]
            states = [state]
            for j in range(0,len(inc),2):
                pair = inc[j:j+2]
                step = pair[0]['step_m']
                check([v['kind'] for v in pair]==['psm1','psm3'] and all(v['accepted'] and v['readback']
                      and v['step_m']==step and 0.<step<=.00005 and v['start']==start+j
                      and v['end']==start+j+2 for v in pair),'missing motor readback')
                travel.append(travel[-1]+1000.*step)
                states.append(spans(nodes[143],nodes[start+j+1]))
            check(abs(travel[-1]-item['requests']['baseline'])<1.e-9,'missing motion')
            results = entry['results'] = {}
            for mode in MODES:
                index = prefix(travel,item['requests'][mode])
                results[mode] = dict(readback_tick=start+2*index,matched_mm=travel[index],
                                     spans=states[index])
            entry['neutral_readbacks_mm'] = [x for x,y in zip(travel,states,strict=True) if y['neutral']]
    return rows


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing trajectory')
    entries = [v for r in rows.values() for v in r.values()]
    groups = [[v for v in r.values() if 'results' in v] for r in rows.values()]
    pulls = [v for g in groups for v in g]
    final = [g[-1] for g in groups if g]
    summary = {}
    for mode in MODES:
        last = [x['results'][mode]['spans'] for x in final]
        summary[mode] = dict(neutral=sum(t['neutral'] for t in last),
            max_abs_outer_mm=max(abs(t['outer']['mm']) for t in last),
            shorter=sum(x['results'][mode]['matched_mm']<x['results']['baseline']['matched_mm']
                        for x in pulls))
    return dict(observations=len(entries),updates=len(pulls),final=len(final),methods=summary,
                new_motion=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
