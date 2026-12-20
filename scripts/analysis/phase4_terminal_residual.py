"""Can a naturally visible extension distinguish 17 from 18 broken seam links? No control access."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_terminal_growth as base
from phase4_terminal_growth import ROOT,DATA,HOME,read,sha,emit,check,dual,POST,PARK,FINAL,lock,eye,prior,METHODS

ID = 'phase4_terminal_residual_v1'
OUT = DATA/ID
PIN = '8f13baaed74681d7490cfd16703b11426bd6556d5173d51f65e3ca97b7717b3e'
PINS = {
    'phase4_visual_chain_v4':'043c9b5f9532b9b8587c80f96ef8c8e752903abe2bcdc80420fe5ff92bd5b245',
    'phase4_visual_chain_v5':'b48b4a41b352206dc09dd3c25c45c73d74cb3979c2d36bf5c181a51dc5d57720',
    'phase4_visual_chain_v6':'f09502ec44dbd1cd6020e4c5e283bb7329325f7ab105623371b4d2e35647dfb0',
    'phase4_visual_chain_v7':'d1891d6525343185571a29b827208e19c65825b1fc56643bedb7345e86fa87b9',
    'phase4_visual_chain_v8':'f8691ec352ee6cfade0b756494fc6194f8beaf1e23de077802ff1368a1bb9ff5',
    'phase4_visual_chain_v9':'446792272789ffcb1eba664cdfcc55c091d55a8360616e40e4b27d6c2c192a39',
    'phase4_visual_chain_v10':'9f4b3f0c49b123122b4c2087a2d44b98018c80f8326e77a268ba5399907b8cc8',}
TIMES = {POST:456,PARK:457,FINAL[0]:560,FINAL[1]:561}


def schedule():
    result = {}
    for g,pin in PINS.items():
        p = HOME/g
        check(sha(p/'chain/summary.json')==pin and read(p/'chain/summary.json')['physical']==sha(p/'lock.json'),
              'unverified chain')
        files = read(p/'lock.json')
        group = result[g] = {}
        for k in files:
            if k.endswith('/run.json'):
                n = k.split('/')[0]
                tags = {t:v for t,v in TIMES.items() if n+'/'+t+'.npz' in files}
                if tags:
                    check(list(tags)==list(TIMES)[:len(tags)] and PARK in tags,'missing source')
                    group[n] = tags
    return result


def plan():
    p = base.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/base.ID/'summary.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/base.ID/'scores.json')
          and base.plan()==read(p/'start.json'),'changed frozen rules')
    for g,pin in PINS.items():
        p = DATA/g
        r = read(p/'chain/summary.json')
        check(sha(p/'chain/summary.json')==pin and r['physical']==sha(p/'lock.json')
              and r['scores']==sha(p/'chain/scores.json')==sha(HOME/g/'chain/scores.json'),'unbound chain')
    files = [Path(__file__),*(Path(m.__file__) for m in (base,prior,eye,dual,eye.aperture,eye.aperture.direct))]
    return dict(id=ID,parent=PIN,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        slots=schedule(),sources=PINS,methods=list(METHODS),independent_trials=0,authority=False,qualification=False,
        design='After discovery of an early recorded residual, replay the frozen optical rules on every '
        'available third and fourth return in chain V4-V10. Include incomplete and refused cases. Predict '
        'without any material, event, or control label. In a separate process re-read images and verify '
        'cut checkpoints, per-stroke severed counts, per-tick closure count and original scored results. '
        'Report the response at 14, 17 and 18 separately. Neither growth nor visibility certifies severance.')


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    data = {}
    for g,group in cfg['slots'].items():
        data[g] = {n:prior.observe(g,n,tags) for n,tags in group.items()}
        print(g,len(group),flush=True)
    measures = {g:{n:dict(raw=h,pairs=base.pairs(h)) for n,h in group.items()} for g,group in data.items()}
    check(plan()==cfg,'changed inputs')
    emit(OUT/'predictions.json',measures)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,q,tags):
    p = DATA/g
    f = read(p/'lock.json')
    raw = prior.observe(g,n,tags)
    check(q['raw']==raw and q['pairs']==base.pairs(raw),'changed raw optical evidence')
    d,r = [read(dual.evidence(p/n,f,k+'.json')) for k in ('run','result')]
    score = read(p/'chain/scores.json')[n]
    with np.load(dual.evidence(p/n,f,'support.npz'),allow_pickle=False) as z:
        nodes = z['nodes']
    values = {}
    for k,x in q['pairs'].items():
        j,t = x['ticks']
        i = 4 if k in FINAL else 3
        e = score['damage']['events'][i-1]
        cp = r['checkpoints']['visual_step_'+str(i)+'_4']
        count = sum(v['constraints'] for v in r['tissue']['cut_events'][:i])
        check(t==d[k]['steps'] and j==d[POST]['steps'] and x['ids'][-1]==d[k]['digest']
              and r['monitor'][j-1]['closures']==3 and r['monitor'][t-1]['closures']==i
              and cp['closures']==i and cp['edges']==e['edges'] and count==e['edges']['newly_dead_edges']
              and not score['damage']['off_centre'] and not cp['stats']['torn'],'inconsistent topology')
        values[k] = dict(x,edges=e['edges'],exact=e['exact'],state=sha256(nodes[[j-1,t-1]].tobytes()).hexdigest(),
                         bands=prior.validate(raw[k]['reading']),verified=score['verified'])
    return values


def summarize(rows):
    slots = schedule()
    check(list(rows)==list(slots),'missing cohort')
    sets = {n:[] for n in (14,17,18)}
    for g,group in rows.items():
        check(list(group)==list(slots[g]),'missing trajectory')
        for n,h in group.items():
            check(list(h)==list(slots[g][n])[1:],'missing image')
            for k,x in h.items():
                e = x['edges']
                v = e['newly_dead_edges']
                z = x['result']
                a,m = z['mad'],z['median']
                check((v in (17,18) if k in FINAL else v==14) and x['exact']==(v!=17)
                      and e['prefix_rows']==e['farthest_row_end']==v//2 and e['farthest_partial_row_end']==(v+1)//2
                      and x['start']==POST and x['ticks']==[TIMES[POST],TIMES[k]] and len(set(x['ids']))==3
                      and not z['authority'] and not any(x['deleted'][key] for key in METHODS)
                      and list(x['bands'])==list(eye.BANDS)
                      and z['single']==(all(x['bands'][b]['visible'] for b in eye.BANDS[:3])
                                        and not x['bands']['beyond']['visible'])
                      and z['difference']==(z['delta'] is not None and z['delta']>.12)
                      and (m is not None)==(a is not None)==(len(z['common'])>=4)
                      and z['robust']==(m is not None and 0.<=a<=.15 and m-a>.12)
                      and z['agreement']==(z['robust'] and z['single']),'changed outcome')
                sets[v].append((g,n,x))
    report = {}
    for v,batch in sets.items():
        report[str(v)] = dict(n=len(batch),recordings=len({(g,n) for g,n,x in batch}),
            unique=len({tuple(x['ids']) for g,n,x in batch}),states=len({x['state'] for g,n,x in batch}),
            missing=sum(x['result']['median'] is None for g,n,x in batch),
            positive={a:sum(x['result'][a] for g,n,x in batch) for a in METHODS})
    return dict(groups=report,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified pairs')
    rows = {g:{n:grade(g,n,q,cfg['slots'][g][n]) for n,q in group.items()}
            for g,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed archive')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
