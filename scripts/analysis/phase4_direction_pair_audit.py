"""Bind the independent optical forecast to actual contacts only after the image lock."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np

import phase4_direction_pair as trial
import phase4_direction_pair_reader as vision
import phase4_bank_stress_audit as stress
from phase4_bank_stress_audit import prior,check,read,sha,SLOTS,HOME
import phase4_global_change_audit as separation

ORIGINAL = prior.one


def setup(exp,pin):
    with patch.object(stress,'trial',trial):
        old = stress.setup(exp,pin)
    modules = (separation,separation.prior,separation.eye,separation.eye.shaft,separation.eye.jaw,
               separation.material,vision,vision.interval)
    return dict(old,approach=exp.ARM,program=sha(Path(__file__)),
                optical_inputs={m.__name__:sha(Path(m.__file__)) for m in modules})


def source(folder,files):
    """The local manifest may only be exported after both replay and physical grading."""
    def history(batch,name):
        check(batch==folder.parent.name and name==folder.name and
              sha(folder/'run.json')==files[name+'/run.json'],'unbound paired images')
        return folder,files,read(folder/'run.json')
    return patch.object(separation.prior,'history',history)


def decisions(observed,cfg):
    stream = []
    for i,x in enumerate(observed['observations']):
        ids = observed['images'][3+2*i:5+2*i]
        values = {k:x['results'][k]['mm'] for k in vision.interval.SOURCES}
        check(x['missing']==4 and x['ms']>0. and not observed['authority'],'missing feature controls')
        stream.append((ids,values))
    return vision.causal(stream,cfg['radii'],cfg['limits_mm'])


def one(folder,files):
    record = ORIGINAL(folder,files)
    name = folder.name
    group = folder.parent.name
    cfg = read(folder.parent/'registration.json')['binding']['field_protocol']
    scheme = separation.schedule(group,files,name)
    with source(folder,files):
        values = separation.observe(group,name,scheme)
    check(values['ticks']==list(trial.TICKS[:len(values['ticks'])]),'different primary timestamps')
    return dict(record,separation=values,approach=decisions(values,cfg))


def predict(exp,pin):
    with patch.multiple(prior,setup=setup,trial=trial,one=one):
        prior.predict(exp,pin)


def commands(rec,order):
    events = rec['events']
    check(len(order)==14 and len(events)<=14 and (not rec['complete'] or len(events)==14),
          'changed number of movements')
    for i,x in enumerate(events):
        delta = sum(order[:i+1])
        check(x['index']==1 and x['start']==354+2*i and abs(order[i])<=4
              and abs(delta)<=20 and sum(map(abs,order))<=48 and x['target_m']==[0.,-delta/80000.],
              'unregistered right motion')
    return dict(attempted=len(events),readbacks=sum(x['readback'] for x in events))


def digest(*parts):
    items = [x.tobytes() if isinstance(x,np.ndarray) else
             json.dumps(x,sort_keys=True,allow_nan=False).encode() for x in parts]
    return sha256(b''.join(items)).hexdigest()


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    with patch.multiple(stress,trial=trial,verify_path=commands):
        f = stress.field(exp,d,r,observed,files,folder,nodes,tcp,u)
    raw = observed['separation']
    check(observed['approach']==decisions(raw,read(exp.SPEC)),'changed shadow')
    scheme = separation.schedule(exp.ID,files,folder.name)
    with source(folder,files):
        g = separation.grade(exp.ID,folder.name,raw,scheme)
    check(len(nodes)==len(tcp)==len(r['monitor']) and len(nodes)>=358 and
          not d['released'] and d['closures']==2 and r['dedicated']['exited'] and r['dedicated']['ports_free']
          and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in r['rcm']),
          'unverified closed return or simulator exit')
    rec = d['recovery']
    arm = SLOTS.index(folder.name)
    targets = -np.cumsum(trial.ORDERS[arm])*.0125
    check(targets[5]==(-.25 if exp.ARM=='high' else .05) and
          np.allclose(targets[9:],-.15 if arm%2 else -.1,rtol=0.,atol=1.e-12),'different paired path')
    err = []
    for j,step in enumerate(f['deep_trace']):
        xyz = tcp[352,:,:,3].copy()
        if j:
            xyz[1] += .001*targets[min((j-1)//2,13)]*u
        err.append((1000.*np.linalg.norm(tcp[353+j,:,:,3]-xyz,axis=1)).tolist())
    check(np.isfinite(err).all() and np.max(err)<=.01 and (len(tcp)<374 or
          np.array_equal(tcp[373:],np.broadcast_to(tcp[373],tcp[373:].shape))),'unconfirmed position or hold')
    f['origin'] = digest(nodes[352],tcp[352])
    f['prepared'] = digest(nodes[357],tcp[357])
    f['state'] = digest(nodes[:358],tcp[:358],r['monitor'][:358],r['tracking'][:358],rec['events'][:2])
    f['images'] = digest(g['images'][:5])
    f['error_mm'] = np.max(err,axis=0).tolist()
    f['contact'] = stress.check_contacts(f['deep_trace'],r.get('error'),len(r['tracking']),len(nodes))
    f['direction'] = []
    for i,(item,pred) in enumerate(zip(g['frames'],observed['approach'],strict=True)):
        t = item['tick']
        measured = {k:item['results'][k]['mm'] for k in vision.interval.SOURCES}
        truth = item['relative']['full']
        label = separation.CLASSES[truth['action']]
        local = d[trial.HD_KEYS[i]]['event']['reply']['current']['measurement']
        check(t==trial.HD_TICKS[i] and pred['images']==[f['hd'][i]['digest'],f['ids'][i+1]]
              and not pred['fresh']['authority'],'mismatched wide and primary observations')
        vote = pred['repeat'] or pred['fresh']
        z = vote['bounds']
        f['direction'].append(dict(pred,tick=t,geometry=item['history'],truth=label,mm=truth['mm'],
            loaded=item['absolute'],estimate=measured,local=local['action'],ms=item['ms'],
            right_inward_mm=-f['deep_trace'][t-354]['outward_mm'][1],
            miss=bool(z and not z[0]<=truth['mm']<=z[1])))
    return f


def summarize(rows):
    with patch.object(prior,'trial',trial):
        result = stress.SUM(rows)
    for name,r in rows.items():
        f = r['field']
        check(f['contact']==stress.check_contacts(f['deep_trace'],r['error'],r['support']['tracked'],
              r['support']['steps']) and max(f['error_mm'])<=.01 and f['path']['readbacks']==f['motion']['verified']
              and (not r['verified'] or f['motion']['holds']==[11,12,13,14] and
                   [x['tick'] for x in f['direction']]==[354,366,374,382]),'missing physical receipts')
    samples = [x for r in rows.values() for x in r['field']['direction']]
    return dict(result,unique_prepared=len({r['field']['prepared'] for r in rows.values()}),
                paired_views=len(samples),fresh_quiet=sum(x['fresh']['added'] for x in samples),
                repeated=sum(x['repeat'] is not None for x in samples),
                misses=sum(x['miss'] for x in samples),within_200_ms=sum(x['ms']<=200 for x in samples),
                simulation_steps=sum(r['support']['steps'] for r in rows.values()),
                verified_cuts=sum(x['passed'] and x['exact'] for r in rows.values() for x in r['damage']['events']),
                off_axis=sum(len(r['damage']['off_centre']) for r in rows.values()),
                autonomous_recoveries=0,full_cuts=0)


def score(exp,pin):
    with patch.multiple(prior,trial=trial,setup=setup,field=field,summarize=summarize):
        prior.score(exp,pin)
