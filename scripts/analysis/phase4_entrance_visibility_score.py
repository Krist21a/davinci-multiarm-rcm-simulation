"""Independent audit of wall visibility through actual third-bite approach and closure."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

import phase4_entrance_visibility_audit as run
from phase4_entrance_visibility_audit import (read,sha,emit,check,lock,OUT,HOME,DATA,SLOTS,source,
                                              eye,STAGES,OFFSETS,CONTROL,NORMAL,RECOVERY)


def grade(g,n,raw,model):
    files = read(HOME/g/'lock.json')
    station = read(HOME/g/'registration.json')['station']
    def get(k):
        p = DATA/g/n/k
        check(sha(p)==files[n+'/'+k],'changed archive')
        return p
    r = read(get('result.json'))
    check(sha(get('run.json'))==r['run_sha256'] and not r['truth'].get('mechanical_cut_planning')
          and r['plain']['removed']==['psm2_TipMarker'] and r['plain']['axis_spheres']==0,
          'different markerless task')
    if raw is None:
        check(len(r['tissue']['cut_events'])<3,'unreported closure')
        return None
    arrival = raw['rows']['arrival']['step']
    monitor = r['monitor']
    cut = r['tissue']['cut_events'][2]
    check(cut['t']==monitor[arrival-1]['time_s'] and cut['constraints']==4
          and monitor[arrival-1]['closures']==2 and monitor[arrival]['closures']==3,
          'not a recorded third bite')
    with np.load(get('support.npz'),allow_pickle=False) as data:
        x,tcp = data['nodes'],data['tcp']
    check(len(x)==len(tcp)==len(monitor) and x.shape[1:]==(14,24,3),'different material history')
    origin = sha256(x[351:353].tobytes()+tcp[352].tobytes()).hexdigest()
    pose = model.pose(np.asarray(raw['pose']))
    sweep = eye.sectors(pose,model.blade_local())
    assessed = {}
    for stage,y in raw['rows'].items():
        t = y['step']
        check(monitor[t-1]['closures']==2,'changed prefix')
        endpoints = x[t-1,0,11:13]*1000.
        errors = {}
        for i,k in enumerate(eye.SIDES):
            if k not in y['visual']['sides']:
                continue
            local = y['visual']['sides'][k]['xyz_mm']['contour']
            xyz = np.asarray(station['cam_R'])@local+1000.*np.asarray(station['cam_t'])
            v = dict(norm_mm=float(np.linalg.norm(xyz-endpoints[i])))
            if stage=='arrival':
                d = eye.distances(np.stack((xyz,endpoints[i])),sweep)
                v.update(observed_mm=float(d[0]),actual_mm=float(d[1]))
            errors[k] = v
        assessed[stage] = errors
    return dict(origin=origin,observations=raw,errors=assessed,cut=cut['constraints'])


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases'])==list(run.COHORTS) and cfg['stages']==list(STAGES)
          and cfg['offsets']==list(OFFSETS) and not cfg['authority'],'wrong design')
    sets = {'development':CONTROL,'transfer':(NORMAL,RECOVERY)}
    for g,cohort in rows.items():
        check(list(cohort)==list(SLOTS) and [n for n,v in cohort.items() if v]==cfg['cases'][g],
              'unaccounted slot')
    groups = {}
    for label,cohorts in sets.items():
        complete = [r for g in cohorts for r in rows[g].values() if r is not None]
        stages = {}
        for i,key in enumerate(STAGES):
            seen = both = metal = timely = 0
            errors = []
            for data in complete:
                samples = data['observations']['rows']
                ids = [x['visual']['digest'] for x in samples.values()]
                x = samples[key]
                obs = x['visual']
                err = data['errors'][key]
                check(data['cut']==4 and not data['observations']['authority'] and list(samples)==list(STAGES)
                      and len(set(ids))==8 and x['step']==samples['park_a']['step']+OFFSETS[i]
                      and set(err)==set(obs['sides']) and not obs['authority']
                      and set(err).isdisjoint(obs['missing']) and set(err)|set(obs['missing'])==set(eye.SIDES),
                      'unmatched sample')
                if i>=2:
                    check(obs['reference']==ids[1] and obs['jaw']==('open' if i>=6 else 'closed'),
                          'different parked chart or blade')
                    metal += int(any(z>0 for z in obs['metal'].values()))
                for k,v in err.items():
                    check(np.isfinite(v['norm_mm']) and v['norm_mm']>=0.,'invalid error')
                    errors.append(v['norm_mm'])
                seen += len(err)
                both += int(len(err)==2)
                timely += int(0.<x['ms']<=200.)
            stages[key] = dict(images=len(complete),both=both,visible_ends=seen,
                               any_metal_in_region=metal if i>=2 else None,within_200_ms=timely,
                               mean_mm=sum(errors)/seen if seen else None,max_mm=max(errors,default=None))
        groups[label] = dict(cases=len(complete),origins=len({v['origin'] for v in complete}),stages=stages)
    return dict(groups=groups,closures=sum(x['cases'] for x in groups.values()),
                origins=len({v['origin'] for r in rows.values() for v in r.values() if v}),
                earlier_stops=sum(v is None for r in rows.values() for v in r.values()),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(OUT/'start.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json')
              and cfg==run.plan(cfg['archive']) and not (OUT/'scores.json').exists(),'invalid optical seal')
    verify()
    raw = read(OUT/'predictions.json')
    model = source.run.first.reach.constants()[0]
    rows = {g:{n:grade(g,n,raw[g][n],model) for n in SLOTS} for g in cfg['cases']}
    summary = summarize(rows,cfg)
    verify()
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json'),scorer=sha(Path(__file__))))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--score','supply receipt')
    score(sys.argv[2])
