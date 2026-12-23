"""Bound the effect of a hypothetical last positive request. Never infer optical permission."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_partial_burst_audit as old
from phase4_partial_burst_audit import HOME,ROOT,DATA,SLOTS,read,sha,emit,check,lock,lab,live,ERR

ID = 'phase4_balance_limit_v1'
OUT = DATA/ID
PIN = '55c2361c7edea5fc675bde7fad666d9bdcbd833adccfdfda3dc997524786daea'
TIMES = (465,478,485,486)
MODES = ('static',*ERR)
PREFIX = old.trajectory


def plan(pin):
    p = HOME/old.ID
    s = read(p/'summary.json')
    check(pin==PIN==sha(p/'summary.json')==sha(old.OUT/'summary.json') and
          sha(p/'lock.json')==s['lock']==sha(old.OUT/'lock.json') and lock(old.OUT)==read(p/'lock.json')
          and sha(p/'scores.json')==s['scores']==sha(old.OUT/'scores.json') and s['screen']
          and read(p/'start.json')==old.plan() and s['verification']==sha(HOME/live.ID/'audit/summary.json')
          and s['verification']==sha(live.REPORT/'summary.json'),'different shadow comparison')
    src = dict(old.plan()['inputs'])
    src[Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return dict(id=ID,source=pin,inputs=src,errors_um=ERR,times=list(TIMES),authority=False,
                qualification=False,independent_trials=0,
                design='Native PBD bounds from the short third update in V3 shadow replay. '
                'If and only if a new direct and simultaneous dual positive request were available '
                'at 478, the original fourth grant could spend the unspent balance. Simulate the '
                'upper limit at each combination of nominal and four +/-10 um endpoint deviations '
                'after each update and matched stationary controls. No extra motor budget, no '
                'optical inference. Require every 478 span still inward, exact prefix, no alarms, '
                'no overstretch or dispersion, reduced maximum absolute width change at both '
                '485 and 486 across all comparisons and a normal pair at nominal to screen the '
                'optional fourth update for a new independently gated simulation. No third knife.')


def selections():
    x = read(old.OUT/'predictions.json')['selected']
    check(x==old.proposals(read(live.REPORT/'predictions.json')),'changed short grant')
    return x


def predict(pin):
    cfg = plan(pin)
    seq = selections()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',seq)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def path(w,offer,key):
    a,b = key
    base = PREFIX(w,offer,a)[:478-353]
    tail = np.repeat(base[-1:],8,axis=0)
    remaining = offer['unspent_m']
    check(0.<remaining<=.00015 and abs(remaining+offer['requested_m']-.0003)<1.e-15,
          'unavailable residual grant')
    if b!='static':
        delta = (remaining+(np.array(ERR[b])-np.array(ERR[a]))*1.e-6)/3.
        check((delta>0.).all() and (delta<=.00005).all(),'unbounded readback')
        for i in range(3):
            tail[2*i:,:,:,3] = base[-1,:,:,3]+np.outer((i+1)*delta*[-1.,1.],w.u)
    check(np.array_equal(tail[-3],tail[-1]),'nonstationary pair')
    return np.concatenate((base,tail))


def summarize(selected,rows,control):
    check(list(rows)==list(selected)==list(SLOTS),'missing case')
    alarms = tests = inward = improved = healthy = nominal = chosen = 0
    for n,row in rows.items():
        if not selected[n]['offer']:
            check(row is None,'unrequested intervention')
            continue
        chosen += 1
        check(list(row)==list(ERR),'wrong first deviations')
        for a,pairs in row.items():
            check(list(pairs)==list(MODES),'wrong second deviations')
            for b,x in pairs.items():
                for t in ('465','478'):
                    check(x['frames'][t]==control[n][a]['frames'][t],'different previous contraction')
                check(x['prefix_error_mm']<1.e-6 and list(x['frames'])==
                      [str(t) for t in TIMES if t<=x['end']],'unverified prefix')
                if x['alarms']:
                    alarms += 1
                else:
                    check(x['end']==486 and x['max_slip_mm']<.15 and x['min_kept']>=3 and x['min_deep']>=2,
                          'unreported alarm')
                if b=='static':
                    inward += int(all(v['action']=='would_pull' for v in x['frames']['478'].values()))
                    continue
                tests += 1
                if x['alarms'] or pairs['static']['alarms']:
                    continue
                def maximum(y,t):
                    return max(abs(v['mm']) for v in y['frames'][t].values())
                labels = [v['action'] for t in ('485','486') for v in x['frames'][t].values()]
                normal = all(v=='in_band' for v in labels)
                nominal += int(a==b=='nominal' and normal)
                healthy += int(normal)
                improved += int(all(v in ('in_band','would_pull') for v in labels) and
                                all(maximum(x,t)<maximum(pairs['static'],t) for t in ('485','486')))
    ok = chosen>0 and not alarms and nominal==chosen and improved==tests and inward==chosen*len(ERR)
    return dict(selected=chosen,comparisons=tests,alarms=alarms,inward=inward,improved=improved,normal=healthy,
                nominal=nominal,screen=ok,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg,seq = plan(PIN),selections()
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
              and read(OUT/'predictions.json')==seq and not (OUT/'scores.json').exists(),'different schedule')
    verify()
    runtime = lab.LuaRuntime()
    rows = {}
    for n,v in seq.items():
        rows[n] = None
        if v['offer']:
            w = lab.Replay(live.ID+'/'+n,runtime)
            rows[n] = {}
            with patch.multiple(old,trajectory=path,TIMES=TIMES):
                for a in ERR:
                    rows[n][a] = {b:old.simulate(w,v['offer'],(a,b)) for b in MODES}
                    print(n,a,'done',flush=True)
    s = summarize(seq,rows,read(old.OUT/'scores.json')['rows'])
    check(cfg==plan(PIN) and seq==selections(),'different sources')
    verify()
    emit(OUT/'scores.json',dict(selected=seq,rows=rows))
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print(s,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
