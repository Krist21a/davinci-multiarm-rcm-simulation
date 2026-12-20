"""Compare locked entrance estimates with same-frame and later physical geometry."""
from pathlib import Path
import sys
import numpy as np

import phase4_slit_entrance_audit as exp
from phase4_slit_entrance_audit import (TICKS,METHODS,OUT,eye,cut,native,trial,read,sha,emit,lock,check,
                                          source,HOME,SLOTS,condition)
from phase4_reacquire_cut import lab,EXPECTED


def proof(cfg):
    p = HOME/native.ID
    report = read(p/'summary.json')
    check(cfg['physical']==sha(p/'summary.json')==sha(native.OUT/'summary.json')
          and report['scores']==sha(p/'scores.json')==sha(native.OUT/'scores.json')
          and native.plan(native.PIN)==read(p/'start.json') and
          native.summarize(read(p/'scores.json'),read(p/'start.json'),read(HOME/cut.ID/'scores.json'))
          =={k:v for k,v in report.items() if k not in ('scores','lock')},'invalid native sweep')
    return read(p/'scores.json')


def grade(cfg,raw,witness):
    runtime = lab.LuaRuntime()
    model = source.run.first.reach.constants()[0]
    station = read(trial.OUT/'registration.json')['station']
    prior = read(HOME/cut.ID/'scores.json')
    poses = read(cut.OUT/'predictions.json')
    rows = {}
    for n,g in cfg['cases'].items():
        w = lab.Replay(trial.ID+'/'+n,runtime)
        control = lab.Replay(g+'/'+n,runtime)
        check(prior[n]['input']==poses[n] and cut.ref.initial(control,n)==prior[n]['origin'] and
              np.array_equal(w.x[:353],control.x[:353]),'unmatched initial state')
        row = rows[n] = dict(origin=prior[n]['origin'],observation=raw[n],geometry={})
        for key,ticks in TICKS.items():
            role = condition(key)
            world = control if role=='control' else w
            scene = [world.x[t-1][0,11:13]*1000. for t in ticks]
            exposure = raw[n][key]
            plans = poses[n][role]['poses']
            check(exposure['results']==exp.proximity(exposure['images'],station,plans,model),
                  'changed optical distances')
            actual = row['geometry'][key] = dict(errors=[],sweep={})
            for x,shot in zip(scene,exposure['images'],strict=True):
                residual = {}
                for j,side in enumerate(eye.SIDES):
                    if side not in shot['sides']:
                        continue
                    obs = shot['sides'][side]['xyz_mm']
                    residual[side] = {}
                    for m,y in obs.items():
                        point = np.asarray(station['cam_R'])@y+1000.*np.asarray(station['cam_t'])
                        delta = point-x[j]
                        residual[side][m] = dict(norm_mm=float(np.linalg.norm(delta)),
                            lateral_mm=float(delta@w.u),along_mm=float(delta@w.v),
                            normal_mm=float(delta@np.cross(w.u,w.v)))
                actual['errors'].append(residual)
            for m,q in plans.items():
                if q is None:
                    actual['sweep'][m] = None
                    continue
                tr = eye.sectors(model.pose(np.asarray(q)),model.blade_local())
                distances = eye.distances(np.array(scene).reshape(-1,3),tr).reshape(2,2)
                trace = witness[n][role]['measures'][m]
                matched = []
                for i,t in enumerate(ticks):
                    if t in native.SAMPLES[role]:
                        original = trace[native.SAMPLES[role].index(t)]
                        check(abs(original['distances_mm'][0]-distances[i,0])<1.e-6,'different sweep metric')
                        matched.append(t)
                final = trace[-1]
                check(final['direct']==sorted([x for x in prior[n]['profiles'][role][m]['raw']['dead']
                      if x not in EXPECTED[:10]]),'changed history')
                extra = [x for x in final['direct'] if x not in native.TARGET]
                actual['sweep'][m] = dict(distances_mm=distances.tolist(),matched=matched,extra=extra,
                                           exact=final['direct']==native.TARGET)
    return rows


def bucket():
    return dict(total=0,hit=0,clear=0,unknown=0,miss=0,false_alarm=0)


def accumulate(count,vote,unsafe):
    check(vote in ('hit','clear','unknown'),'invalid vote')
    count['total'] += 1
    count[vote] += 1
    count['miss'] += int(vote=='clear' and unsafe)
    count['false_alarm'] += int(vote=='hit' and not unsafe)


def stats(values):
    a = np.abs(np.asarray(values,float))
    check(np.isfinite(a).all(),'invalid score')
    return dict(count=len(a),mean=float(a.mean()) if len(a) else None,maximum=float(a.max()) if len(a) else None)


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases'])==list(SLOTS) and cfg['pairs']==TICKS and cfg['radius_mm']==.30
          and not cfg['authority'] and not cfg['qualification'] and cfg['methods']==list(METHODS),
          'changed scope')
    reports = {}
    total = visible = matched = timely = 0
    for key,ticks in TICKS.items():
        impact = {m:bucket() for m in METHODS}
        instant = {m:bucket() for m in eye.METHODS}
        errors = {k:{m:[] for m in eye.METHODS} for k in ('norm_mm','lateral_mm','along_mm','normal_mm','distance_mm')}
        outcomes = []
        for n,r in rows.items():
            x,z = r['observation'][key],r['geometry'][key]
            check(x['ticks']==ticks and len({i['digest'] for i in x['images']})==2
                  and list(x['results'])==list(z['sweep'])==list(cut.METHODS),'changed pair')
            for shot,err,ms in zip(x['images'],z['errors'],x['ms'],strict=True):
                check(not shot['authority'] and set(shot['sides'])==set(err)
                      and set(err).isdisjoint(shot['missing']) and set(err)|set(shot['missing'])==set(eye.SIDES),
                      'unreported endpoint')
                total += 1
                visible += int(len(err)==2)
                timely += int(0.<ms<=200.)
                for item in err.values():
                    for m,measured in item.items():
                        for k,v in measured.items():
                            errors[k][m].append(v)
            for pose,pred in x['results'].items():
                actual = z['sweep'][pose]
                check((pred is None)==(actual is None),'lost refusal')
                if pred is None:
                    continue
                matched += len(actual['matched'])
                final = bool(actual['extra'])
                outcomes.append(final)
                for m,v in pred['votes'].items():
                    accumulate(impact[m],v,final)
                if pred['distances_mm'] is None:
                    check(all(x=='unknown' for x in pred['votes'].values()),'missing view classified')
                    continue
                check(pred['votes']==exp.labels(pred['distances_mm']),'altered forecast')
                for est,gt in zip(pred['distances_mm'],actual['distances_mm'],strict=True):
                    for i,m in enumerate(eye.METHODS):
                        val = min(x[i] for x in est)
                        errors['distance_mm'][m].append(val-min(gt))
                        accumulate(instant[m],'hit' if val<=exp.RADIUS else 'clear',min(gt)<=exp.RADIUS)
        reports[key] = dict(poses=len(outcomes),extra=sum(outcomes),final=impact,same_frame=instant,
                            errors={k:{m:stats(a) for m,a in item.items()} for k,item in errors.items()})
    return dict(images=total,both=visible,within_200_ms=timely,origins=len({r['origin'] for r in rows.values()}),
                native_checks=matched,stages=reports,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(OUT/'start.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==exp.plan(cfg['poses'])
              and not (OUT/'scores.json').exists(),'incorrect image seal or repeated grading')
        return proof(cfg)
    evidence = verify()
    rows = grade(cfg,read(OUT/'predictions.json'),evidence)
    summary = summarize(rows,cfg)
    check(verify()==evidence,'changed reference')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json'),scorer=sha(Path(__file__))))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--score','supply optical receipt')
    score(sys.argv[2])
