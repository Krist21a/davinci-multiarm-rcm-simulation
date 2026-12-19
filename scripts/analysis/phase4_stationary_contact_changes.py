"""Read-only contact identity changes at the first mechanical stop, never a control input."""
from collections import Counter
from pathlib import Path

import phase4_stationary_return_screen as replay
from phase4_stationary_return_screen import (HOME,OUT,ID,read,sha,emit,check,DIRECTIONS)

PIN = 'd6c609dccaa613e07e84eba117ddfb024e157e301e6eeaa417990aad5bc7bc0d'


def transition(row):
    check(row['alarms']==['psm1:weak'] and row['after']['deep']<2<=row['before']['deep']
          and row['step']>1 and DIRECTIONS[row['profile']][0]==-1,'different alarm')
    a,b = row['before'],row['after']
    for q in (a,b):
        check(len(set(q['active']))==len(q['active']) and set(q['active'])>=set(q['retained'])
              and len(q['retained'])>=3 and 0.<=q['drift_mm']<.15,'invalid contact evidence')
    return dict(lost=sorted(set(a['active'])-set(b['active'])),gained=sorted(set(b['active'])-set(a['active'])),
                deep=[a['deep'],b['deep']],active=[len(a['active']),len(b['active'])])


def summarize(events,scores):
    expected = [(n,k,m) for n,c in scores.items() for k,seq in c['profiles'].items()
                for m,v in seq.items() if v['alarms']]
    check([(x['name'],x['level'],x['profile']) for x in events]==expected,'missing alarm')
    groups = Counter()
    for x in events:
        trial = scores[x['name']]['profiles'][x['level']][x['profile']]
        check(x['change']==transition(x) and x['step']==trial['steps'] and x['alarms']==trial['alarms']
              and x['after']['deep']==trial['min_deep'][0] and set(x['change']['lost'])<=set(x['before']['active'])
              and max(x[k]['drift_mm'] for k in ('before','after'))<=trial['max_drift_mm'][0],
              'inconsistent terminal contact')
        groups[x['name'].split('/')[0]+'/'+','.join(map(str,x['change']['lost']))] += 1
    return dict(n=len(events),groups=dict(groups),worst_left_mm=max(x['after']['drift_mm'] for x in events),
                authority=False,qualification=False)


def collect():
    p = HOME/ID
    summary = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(OUT/'summary.json') and
          sha(p/'scores.json')==summary['scores']==sha(OUT/'scores.json') and
          sha(p/'lock.json')==summary['lock']==sha(OUT/'lock.json') and
          read(OUT/'lock.json')==replay.lock(),'different experiment')
    scores = read(p/'scores.json')
    traces = read(OUT/'traces.json')
    events = []
    for n,r in traces.items():
        for k,group in r['profiles'].items():
            for m,record in group.items():
                check(replay.classify(record,int(k))==scores[n]['profiles'][k][m],'unmatched run')
                rows = record['rows']
                if rows[-1]['alarms']:
                    a,b = rows[-2:]
                    check(not a['alarms'] and a['step']+1==b['step'],'not the first alarm')
                    event = dict(name=n,level=k,profile=m,step=b['step'],alarms=b['alarms'],
                                 before=a['psm1'],after=b['psm1'])
                    events.append(dict(event,change=transition(event)))
    return dict(parent=PIN,source=sha(Path(__file__)),events=events,summary=summarize(events,scores))


if __name__=='__main__':
    target = OUT/'contact_changes.json'
    check(not target.exists(),'already checked')
    emit(target,collect())
    print('seal',sha(target),flush=True)
