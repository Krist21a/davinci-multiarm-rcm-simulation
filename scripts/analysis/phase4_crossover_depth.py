"""Post hoc attribution of paired width errors. No image selection or controller changes."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_relax_depth_effect as depth
import run_phase4_support_crossover_v1 as exp
from run_phase4_support_crossover_v1 import SLOTS,read,check,sha,emit,DATA,HOME,ROOT,live
import phase4_support_crossover_audit as audit

ID = 'phase4_crossover_depth_v1'
OUT = DATA/ID
PIN = 'dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539'
P = HOME/exp.ID
LABELS = depth.LABELS


def plan():
    p = read(P/'field/summary.json')
    check(sha(P/'field/summary.json')==PIN and p['support_pair']['matched']==4 and
          p['scores']==sha(P/'field/scores.json') and p['lock']==sha(P/'field/lock.json') and
          p['physical']==sha(P/'lock.json') and p['widths']['hd']['counts']==dict(in_band=20),
          'unexpected original HD results')
    files = [Path(__file__),Path(depth.__file__),Path(audit.__file__),Path(depth.prior.__file__)]
    return dict(id=ID,source=exp.ID,parent=PIN,labels=list(LABELS),slots=list(SLOTS),post_hoc=True,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='All 20 original HD judgments, rows 4 through 7 and columns 1 and 14. First '
               'reconstruct each width reading using saved optical endpoints and the original '
               'optical loading frame. Separately subtract the stationary tick 354 and compare '
               'the remaining 16 readings against a matched, same-cut baseline. Use existing '
               'four-variable Shapley attribution for change of outer and inner rays and axial '
               'depth. Report signed errors at the inward peak by active arm, and all loaded '
               'misses. No change to optical output, parameters, truth isolation or authority.')


def difference(estimated,actual):
    error = {k:estimated['effects_mm'][k]-actual['effects_mm'][k] for k in LABELS}
    check(abs(sum(error.values())-(estimated['mm']-actual['mm']))<1.e-8,'unattributed error')
    return dict(estimated=estimated,actual=actual,error=error)


def assess(key,row,files,station):
    path = exp.OUT/key
    check(sha(path/'support.npz')==files[key+'/support.npz'] and sha(path/'run.json')==
          files[key+'/run.json'] and audit.identical(row['field']['crossover']),'different history')
    d = read(path/'run.json')
    with np.load(path/'support.npz',allow_pickle=False) as raw:
        nodes = raw['nodes']
    rotation,origin = depth.prior.previous.work.sensor.validate_camera(station)
    def truth(tick):
        return (nodes[tick-1,4:8][:,[1,14]]-origin)@rotation
    def optical(record):
        return np.asarray(record['facts']['xyz'],float)[:,[0,2]]
    def compare(a,b,t1,t2):
        return difference(depth.attribution(a,b),depth.attribution(truth(t1),truth(t2)))
    samples = []
    for i,(k,s) in enumerate(zip(live.HD_KEYS,row['field']['hd'],strict=True)):
        tick = live.HD_TICKS[i]
        reply = d[k]['event']['reply']
        before,now = optical(reply),optical(reply['current']['baseline'])
        m = s['measures']['hd']
        check(s['tick']==tick and m==reply['current']['baseline']['measurement'] and
              m['rows']==[4,5,6,7] and m['pair']==[1,14] and
              all(np.allclose(1000.*np.linalg.norm(data[:,1]-data[:,0],axis=1),m[field],atol=1.e-8,rtol=0.)
                  for data,field in ((before,'ref_mm'),(now,'cur_mm'))),'different optical endpoints')
        loaded = compare(before,now,144,tick)
        check(abs(loaded['estimated']['mm']-m['e_out_mm'])<1.e-8 and
              abs(loaded['actual']['mm']-s['reference']['original']['mm'])<1.e-8,'different width')
        if i==0:
            home = now
        samples.append(dict(tick=tick,side=row['field']['actual'][0]['side'],loaded=loaded,
            missed=s['reference']['original']['action']=='would_pull',
            stationary=compare(home,now,354,tick) if i else None))
    return samples


def group(items):
    check(items,'missing observations')
    for v in items:
        check(difference(v['estimated'],v['actual'])==v,'changed decomposition')
    return dict(n=len(items),actual_mm=float(np.mean([v['actual']['mm'] for v in items])),
                estimated_mm=float(np.mean([v['estimated']['mm'] for v in items])),
                signed_error_mm={k:float(np.mean([v['error'][k] for v in items])) for k in LABELS})


def summarize(rows):
    check(list(rows)==list(SLOTS) and all([v['tick'] for v in path]==list(live.HD_TICKS)
          for path in rows.values()),'missing comparison')
    samples = [v for path in rows.values() for v in path]
    peak = [v for v in samples if v['tick']==366]
    return dict(loaded=group([v['loaded'] for v in samples]),
        missed=group([v['loaded'] for v in samples if v['missed']]),
        stationary=group([v['stationary'] for v in samples if v['stationary']]),
        peak={k:group([v['stationary'] for v in peak if v['side']==k]) for k in ('left','right')},
        post_hoc=True,authority=False,new_trials=0,qualification=False)


def score(pin):
    check(read(OUT/'start.json')==plan() and sha(OUT/'start.json')==pin and
          sha(P/'lock.json')==sha(exp.OUT/'lock.json') and not (OUT/'scores.json').exists(),
          'changed evidence')
    files = read(P/'lock.json')
    check(sha(P/'registration.json')==files['registration.json'],'changed camera')
    station = read(P/'registration.json')['station']
    source = read(P/'field/scores.json')
    rows = {k:assess(k,source[k],files,station) for k in SLOTS}
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,protocol=pin,scores=sha(OUT/'scores.json'),parent=PIN))
    print(summary['peak'],summary['missed'],flush=True)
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
