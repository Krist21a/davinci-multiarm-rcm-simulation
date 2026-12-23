"""Retrospective attribution of final support refusals. No actuator interface."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_span_partition as reader
import phase4_visible_span as evaluator
from phase4_strip_transfer import live,HOME,ROOT,DATA,read,sha,emit,check,lock,SLOTS,ID as PRIOR

ID = 'phase4_burst_partition_v1'
OUT = DATA/ID
PIN = '66e37ac69e0291d47ea4bd4817aa1c09b84a25c0ff79e790c532f4cad06cae4d'


def plan(pin):
    p = HOME/PRIOR
    s = read(p/'summary.json')
    src = HOME/live.ID
    evidence = src/'audit'
    check(pin==PIN==sha(p/'summary.json')==sha(DATA/PRIOR/'summary.json') and
          s['verification']==sha(evidence/'summary.json')==sha(live.REPORT/'summary.json')
          and s['scores']==sha(p/'scores.json') and sha(src/'lock.json')==sha(live.OUT/'lock.json')
          and sha(src/'lock.json')==read(evidence/'start.json')['physical']
          and sha(src/'registration.json')==read(src/'lock.json')['registration.json']
          and sha(evidence/'scores.json')==read(evidence/'summary.json')['scores'],'changed trials')
    files = [Path(__file__),Path(reader.__file__),Path(reader.reader.__file__),Path(evaluator.__file__),
             Path(evaluator.history.prior.__file__),Path(evaluator.lens.__file__)]
    return dict(id=ID,witness=pin,physical=sha(src/'lock.json'),source=live.ID,
                inputs={x.relative_to(ROOT).as_posix():sha(x) for x in files},
                authority=False,qualification=False,independent_trials=0,
                design='After examining terminal stops, quantify the discrepancy between the HD '
                'and raw corner measurements at each observed shutter. Do not discard guarded '
                'refusals or reinterpret raw unapproved observations as action inputs. Use the '
                'previous symmetric decomposition across the eight bearing, depth and metric '
                'substitutions, including row effects. Only after freezing the calculations, '
                'check visibility of nominal material stations and separate errors relative to '
                'row-matched material widths. No inferred force or permissions.')


def optical(reply):
    base,t = reply['current']['baseline'],reply['current']['transverse']
    obs = t['result']
    a,b = base['measurement'],obs['corner']
    item = dict(hd=a,transverse=b,accepted=obs['guarded']==b and b['usable'],images=t['ids'])
    if a['usable'] and b['usable']:
        xyz = [[reply['facts']['xyz'],base['facts']['xyz']],[obs['reference'],obs['current']]]
        item.update(axis=t['u'],points=np.asarray(xyz)[:,:,:,[0,2]].tolist())
    return dict(item=item,partition=reader.partition(item))


def predict(pin):
    cfg = plan(pin)
    files = read(HOME/live.ID/'lock.json')
    records = {}
    for n in SLOTS:
        path = live.OUT/n/'run.json'
        check(sha(path)==files[n+'/run.json'],'changed observations')
        d = read(path)
        records[n] = [optical(d[k]['event']['reply']) for k in d['recovery']['observed']]
    check(cfg==plan(pin),'different sources')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(n,series,files,station,verified):
    folder = live.OUT/n
    check(sha(folder/'support.npz')==files[n+'/support.npz'],'changed material history')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        nodes = f['nodes']
    R,t = (np.asarray(station[k]) for k in ('cam_R','cam_t'))
    check(t.shape==(3,) and np.allclose(R.T@R,np.eye(3),atol=1.e-7),'unverified camera')
    def visible(tag,step,expected):
        image,digest = evaluator.history.prior.frame(folder,files,tag)
        check(digest==expected,'wrong exposure')
        mask = evaluator.visible(image,(nodes[step-1,4:8][:,evaluator.COLS]-t)@R)
        return [mask[0],mask[1]]
    start = visible('arrival',144,series[0]['item']['images'][0])
    report = []
    for i,(r,rec) in enumerate(zip(series,verified['observation']['observations'],strict=True)):
        item,rho = r['item'],r['partition']
        step = live.task.TICKS[i]
        check(rec['hd']==item['hd'] and item['images']==rec['images'] and
              (not item['accepted'] or rec['transverse']==item['transverse']),'unmatched width')
        observed = visible('recovery_'+str(i),step,item['images'][1])
        common = None if rho is None else reader.material(nodes,step,rho['common'])
        ranges = {}
        for key in ('hd','transverse'):
            m = item[key]
            if m['usable']:
                check(m['pair']==[1,14],'different measurement')
                actual = reader.material(nodes,step,m['rows'])
                ranges[key] = dict(actual=actual,error=m['e_out_mm']-actual)
        report.append(dict(tick=step,loaded=start,current=observed,common=common,ranges=ranges))
    return report


def summarize(raw,physical):
    check(list(raw)==list(physical)==list(SLOTS),'missing slot')
    results = {}
    count = pairs = 0
    for n,seq in raw.items():
        for i,(r,p) in enumerate(zip(seq,physical[n],strict=True)):
            item,delta = r['item'],r['partition']
            check(delta==reader.partition(item) and p['tick']==live.task.TICKS[i]
                  and all(type(q) is int and 0<=q<16 for q in p['loaded']+p['current']),
                  'incorrect decomposition')
            for key,v in p['ranges'].items():
                check(item[key]['usable'] and item[key]['e_out_mm']-v['actual']==v['error'],
                      'changed material reference')
            count += 1
            pairs += int(delta is not None)
        a = p['loaded']
        b = p['current']
        results[n] = dict(tick=p['tick'],common_mm=p['common'],both_visible=(a[0]&a[1]&b[0]&b[1]).bit_count(),
                          guarded=item['accepted'],parts_mm=delta and delta['parts_mm'],errors=p['ranges'])
    return dict(observations=count,paired=pairs,terminal=results,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan(PIN)
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
          and not (OUT/'scores.json').exists(),'changed calculation')
    raw = read(OUT/'predictions.json')
    scores = read(HOME/live.ID/'audit/scores.json')
    files = read(HOME/live.ID/'lock.json')
    station = read(HOME/live.ID/'registration.json')['station']
    physical = {n:assess(n,raw[n],files,station,scores[n]) for n in SLOTS}
    summary = summarize(raw,physical)
    check(cfg==plan(PIN) and lock(OUT)==read(OUT/'lock.json'),'changed records')
    emit(OUT/'scores.json',dict(records=raw,physical=physical))
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply audit or optical seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
