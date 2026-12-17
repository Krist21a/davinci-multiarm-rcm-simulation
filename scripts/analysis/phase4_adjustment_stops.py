"""Inspect failed optical checks on fixed development histories. No simulation or new control."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','vision','learn')]
import run_phase4_second_adjustment_v2 as exp
import phase4_second_adjustment_audit as audit
import phase4_second_landmark as landmark
import phase4_second_start as bounded
from run_phase4_second_adjustment_v2 import HOME,ROOT,DATA,SLOTS,read,sha,emit,check,live
from phase4_second_approach import reading,stage,distance

ID = 'phase4_adjustment_stops_v1'
OUT = DATA/ID
ARCHIVE = HOME/exp.ID/'continuation'
INPUTS = {
    'phase4_function_clock_v1/summary.json': 'fc5ce163da7cdc69954d8a76c879eb91d6f983d5ae6d999de4cf1edddd8eea8d',
    exp.base.ID+'/continuation/summary.json': '2475ffd94eda274afe0fc8c9fc5364055786827c0e7f5e32430cf31a56c93060',
    exp.ID+'/continuation/summary.json': '651187c7443a167f5aa907ce65854eb951c8d143ab1486b401543166b6217df8',
}


def registration():
    check(all(sha(HOME/p)==pin for p,pin in INPUTS.items()),'different performance cohorts')
    report = read(ARCHIVE/'summary.json')
    check(sha(ARCHIVE/'scores.json')==report['scores'] and sha(ARCHIVE/'lock.json')==report['lock']
          and sha(Path(audit.__file__))==report['scorer'] and not report['passed']
          and sha(ARCHIVE.parent/'lock.json')==report['physical'],'changed adjustment audit')
    sources = [Path(module.__file__) for module in (exp,live,audit,landmark,bounded,live.path)]
    return dict(id=ID,inputs=INPUTS,files={p.relative_to(ROOT).as_posix():sha(p)
                for p in [Path(__file__),*sources]},slots=SLOTS,
                design='Post hoc diagnostics on all four known second adjustment stops. Preserve original '
                       'first refusal and record all observed extra checks separately. Resolve paired target '
                       'displacements along camera coordinates in mm. Test both measured poses against '
                       'current and uncut directions. Keep 200 ms performance from three distinct series '
                       'of complete camera excursions. No retries, movement, threshold changes or qualification.')


def displacement(a,b):
    delta = 1000.*(b-a)
    return dict(xyz_mm=delta.tolist(),norm_mm=distance(a,b))


def adjusted(log,frames,station,model):
    q = live.gate.command(log['adjustment']['proposal'])
    ref = live.gate.reference.reference(log['observations']['settled'],station)
    R,t = exp.sensor.validate_camera(station)
    current = model.pose(q)
    result = {}
    for key in live.TAGS:
        obs = reading(frames[key],log[key],R,t,model)
        seen = current.copy()
        seen[:,3] = obs['tip']
        drift = distance(obs['target'],np.asarray(log['continuation']['evidence']['target']))
        checks = {}
        for axes,(u,v) in (('current',(obs['u'],obs['v'])),('uncut',ref['axes'][:2])):
            for source,pose in (('command',current),('image',seen)):
                a = stage.geometry(model,pose,obs['front'],u,v)
                b = stage.alignment(model,pose,obs['front'],u,v)
                checks[axes+'_'+source] = dict(geometry=bool(a['ok']),clearance_mm=a['clearance_mm'],
                    aligned=bool(b['admissible']),degrees={k:b[k+'_deg'] for k in ('shaft','hinge','blade')})
        result[key] = dict(drift_mm=drift,stable=drift<=.05,checks=checks)
    return result


def diagnose(name,frames,score,registration,constants):
    log = read(exp.OUT/name/'run.json')
    model,limits,protocol = constants
    station = registration['station']
    pairs = {}
    for label,keys in (('park',landmark.TAGS),('near',exp.base.live.EXTENSION),('adjusted',live.TAGS)):
        if not any(k in frames for k in keys):
            continue
        items = [frames[k]['result'] for k in keys]
        check(all(item['digest']==log[k]['digest'] for k,item in zip(keys,items,strict=True)),
              'different exposure')
        pairs[label] = dict(midpoint=displacement(*(landmark.target(i) for i in items)),
            aim=displacement(*(np.asarray(i['landmark']['point_m']) for i in items)),
            tip=displacement(*(np.asarray(i['chart']['tip_m']) for i in items)),
            midpoint_errors_mm=[score['targets'][k]['error_mm'] for k in keys])
    result = dict(stop=score['error'],pairs=pairs)
    if score['continuation']['confirmed']:
        candidates = [bounded.single(frames[k],log[k],station,model,limits,protocol,
                      registration['binding']['settings']) for k in exp.base.live.EXTENSION]
        result['proposals'] = dict(start_mm=distance(*(model.pose(np.asarray(c['start_q']))[:,3]
                                                      for c in candidates)),
            aim_mm=distance(*(np.asarray(c['target_m']) for c in candidates)))
    if score['adjustment']['issued']:
        result['adjusted'] = adjusted(log,frames,station,model)
    return result


def summarize(rows):
    baseline,approach,latest = [read(HOME/p) for p in INPUTS]
    series = [dict(n=baseline['excursions'],timely_200_ms=baseline['excursions_timely']),
              approach['visits'],latest['visits']]
    check(list(rows)==SLOTS and {k:v['stop'] for k,v in rows.items()}==latest['stops'],
          'changed history')
    old = read(ARCHIVE/'scores.json')
    for name,row in rows.items():
        check(list(row['pairs'])==['park','near','adjusted'][:1+int(old[name]['continuation']['issued'])
              +int(old[name]['adjustment']['issued'])] and
              ('proposals' in row)==old[name]['continuation']['confirmed']
              and ('adjusted' in row)==old[name]['adjustment']['issued'],'incomplete pairs')
        for pair in row['pairs'].values():
            for kind in ('midpoint','aim','tip'):
                d = pair[kind]
                check(len(d['xyz_mm'])==3 and abs(np.linalg.norm(d['xyz_mm'])-d['norm_mm'])<1.e-9,
                      'wrong camera distance')
    large = [pair['midpoint'] for row in rows.values() for pair in row['pairs'].values()
             if pair['midpoint']['norm_mm']>.05]
    tests = [v for row in rows.values() for v in row.get('adjusted',{}).values()]
    cases = [c for v in tests for c in v['checks'].values()]
    return dict(pairs=sum(len(r['pairs']) for r in rows.values()),over_limit=len(large),
                over_limit_depth_alone=sum(abs(d['xyz_mm'][2])>.05 for d in large),
                max_angle_deg=max(max(c['degrees'].values()) for c in cases),
                min_clearance_mm=min(c['clearance_mm'] for c in cases),
                max_drift_mm=max(v['drift_mm'] for v in tests),
                visits=sum(v['n'] for v in series),timely_200_ms=sum(v['timely_200_ms'] for v in series),
                second_bites=latest['actual_second_bites'],authority=False,qualification=False)


def run():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    for file in ('summary.json','scores.json','lock.json'):
        check(sha(ARCHIVE/file)==sha(exp.OUT/'continuation'/file),'archive disagreement')
    batch,_,second = audit.replay.verify(exp,read(ARCHIVE/'summary.json')['lock'])
    records = read(ARCHIVE/'scores.json')
    constants = exp.first.reach.constants()
    rows = {n:diagnose(n,second[n]['landmarks'],records[n],batch,constants) for n in SLOTS}
    report = summarize(rows)
    check(registration()==plan,'changed diagnostic inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    run()
