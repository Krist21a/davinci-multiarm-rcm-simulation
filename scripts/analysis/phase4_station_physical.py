"""Physical checks for the alternate ECM images. Called only after predictions are sealed."""
from statistics import median

import numpy as np

from phase4_station_observe import (rig,prior,check,read,sha,ROLES,SLOTS,OUT,WIDE,NARROW,validate_camera)
import phase4_closed_stage_audit as closed


def distance(a,b):
    return max(float(np.max(np.abs(x-y))) for x,y in zip(a,b,strict=True))


def stable_poses(stops,cfg,home,calibration):
    largest = 0.
    returned = 0.
    for tag,stop in stops.items():
        back = np.asarray(stop['return_R']),np.asarray(stop['return_t'])
        returned = max(returned,distance(home,back))
        check(len(stop['stations'])==len(cfg['poses']),'incomplete sweep')
        for index,view in enumerate(stop['stations']):
            pose = validate_camera(view)
            if index==0:
                largest = max(largest,distance(home,pose))
            expected = calibration.setdefault(index,pose)
            largest = max(largest,distance(expected,pose))
            check(view['pose']==cfg['poses'][index] and (NARROW in view)==(tag=='arrival'),
                  'wrong lens assignment')
    distinct = len(calibration)==len(cfg['poses']) and all(
        distance(x,y)>1.e-8 for i,x in calibration.items() for j,y in calibration.items() if i<j)
    return dict(max_matrix_delta=largest,max_return_delta=returned,distinct=distinct,
                stable=distinct and max(largest,returned)<=1.e-8)


def compare_arrays(folder,previous):
    result = {}
    with np.load(folder/'support.npz',allow_pickle=False) as a,np.load(
            previous/'support.npz',allow_pickle=False) as b:
        check(set(a.files)==set(b.files)=={'nodes','tcp','u','v','rest'},'unexpected support arrays')
        for key in a.files:
            x,y = a[key],b[key]
            same = x.shape==y.shape and x.dtype==y.dtype
            result[key] = dict(exact=same and x.tobytes()==y.tobytes(),
                               max_abs=float(np.max(np.abs(x-y))) if same else None)
        frame = closed.geo.orthogonal([a['u'],a['v'],np.cross(a['u'],a['v'])])
        nodes,tcp = a['nodes'],a['tcp']
    return result,nodes,tcp,frame


def one(batch,name,calibration):
    folder,previous = OUT/name,prior.OUT/name
    log,r = [read(folder/(k+'.json')) for k in ('run','result')]
    base,source = [read(previous/(k+'.json')) for k in ('run','result')]
    check(sha(folder/'run.json')==r['run_sha256'] and log['slot']==name
          and sha(OUT/'registration.json')==log['registration_sha256']==r['batch_sha256']
          and r['outcome']==read(OUT/'outcomes.json')[name],'wrong result')
    if r['outcome']!='completed':
        return dict(passed=False,outcome=r['outcome'],error=r.get('error'))
    cfg = batch['sweep']
    stops = log['stops']
    check(log['mode']=='passive_station_replay' and log['authorized'] is False and log['closures']==0
          and log['closed'] and log['ready'] and log['returned']
          and log['seed']==cfg['seed_base']+SLOTS.index(name)
          and r['dedicated']['exited'] and r['dedicated']['ports_free']
          and not r['truth'].get('mechanical_cut_planning') and r['plain']==source['plain']
          and r['plain']['axis_spheres']==0 and r['plain']['removed']==['psm2_TipMarker']
          and sha(folder/'support.npz')==r['support_sha256'] and sha(folder/'final.json')==r['final_sha256']
          and list(stops)==list(ROLES),'invalid physical evidence')
    exact,nodes,tcp,frame = compare_arrays(folder,previous)
    check(len(nodes)==len(tcp)==len(r['tracking'])==len(r['monitor'])==207
          and rig.pairs.joint.digest(nodes,tcp,*frame[:2],128)==r['preload_sha256']==r['expected_preload']
          ==batch['joint']['preload_sha256'][name],'preload or duration mismatch')
    support = closed.grip.verify_support(r,nodes,frame)
    intact = read(folder/'uncut.json')==read(folder/'final.json')==read(previous/'final.json')
    safe = (not r['tissue']['torn'] and all(not a['failures'] and not a['collision_blocks']
            and a['max_drift_m']<=.0005 for a in r['rcm']) and all(h['state']=='stable'
            for m in r['monitor'] for h in m['health'].values()))
    match = {k:r[k]==source[k] for k in ('moves','tracking','monitor','tissue')}
    home = tuple(np.asarray(batch['station'][k]) for k in ('cam_R','cam_t'))
    camera = stable_poses(stops,cfg,home,calibration)
    anchored = True
    for tag,row in stops.items():
        old = base['observations'][tag]
        index = row['steps']-1
        anchored &= (row['stamp']==old['stamp']==r['monitor'][index]['time_s']
                     and row['steps']==old['steps'] and row['q']==old['q'] and row['jaws']==old['jaws']
                     and row['sensor']==stops['reference']['sensor'] and r['checkpoints']['visual_'+tag]['t']==row['stamp'])
    passed = bool(safe and intact and anchored and camera['stable'] and all(match.values())
                  and all(v['exact'] for v in exact.values()))
    return dict(outcome=r['outcome'],passed=passed,exact=exact,matching=match,anchored=anchored,
                intact=intact,healthy=safe,support=support,camera=camera)


def timing(stops):
    rows = [v for group in stops for stop in group.values() for v in stop['stations']]
    profile = {}
    for key,values in [('commands',[v['command_ms'] for v in rows]),
                       ('guards',[v['guards_ms'] for v in rows]),
                       *((k,[v[k]['acquisition_ms'] for v in rows if k in v]) for k in (WIDE,NARROW)),
                       ('storage',[v[k]['store_ms'] for v in rows for k in (WIDE,NARROW) if k in v])]:
        check(all(np.isfinite(x) and x>=0. for x in values),'invalid clock')
        profile[key] = dict(count=len(values),median_ms=median(values) if values else None,
                            maximum_ms=max(values,default=None),late=sum(x>200. for x in values))
    return profile


def verify(batch):
    calibration = {}
    records = {name:one(batch,name,calibration) for name in SLOTS}
    times = timing([read(OUT/n/'run.json').get('stops',{}) for n in SLOTS if records[n]['outcome']=='completed'])
    passed = (all(r['passed'] for r in records.values()) and times[WIDE]['count']==512
              and times[NARROW]['count']==64 and times['storage']['count']==576)
    return dict(records=records,passed=passed,times=times,
                stations={str(i):dict(cam_R=R.tolist(),cam_t=t.tolist()) for i,(R,t) in calibration.items()})
