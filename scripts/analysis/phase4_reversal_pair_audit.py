"""Independent replay including the last stationary crossover exposure."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_direction_pair_audit as initial
from phase4_direction_pair_audit import (trial,vision,stress,prior,check,read,sha,SLOTS,separation,
                                           digest,source,decisions,commands)
import phase4_dual_confirmation_audit as dual

EXTRA = 'final_wide'


def setup(exp,pin):
    return dict(initial.setup(exp,pin),confirmation=sha(Path(__file__)),dual=sha(Path(dual.__file__)),
                reader=sha(Path(dual.session.reader.__file__)),capture=sha(Path(dual.session.wide.__file__)))


def one(folder,files):
    record = initial.one(folder,files)
    last = trial.HD_KEYS[-1]
    d = read(dual.evidence(folder,files,'run.json'))
    if last not in d:
        check(EXTRA not in d and not d['recovery']['complete'],'unpaired last shutter')
        return record
    raw = record['separation']
    check(raw['unpaired']==[last] and d[EXTRA]['hd']==last and d[last]['steps']==d[EXTRA]['steps']==383
          and d[EXTRA]['stamp']==d[last]['stamp'] and d[EXTRA]['paired_digest']==d[last]['digest'],
          'unbound confirmation')
    cfg = read(folder.parent/'registration.json')['binding']['field_protocol']
    axes = d['observations']['arrival']['call']['result']
    frames = [dual.image(folder,files,'arrival',axes['digest'])]
    frames.extend(dual.image(folder,files,k,d[k]['digest']) for k in ('second_park',trial.KEYS[0],last,EXTRA))
    value = dual.session.read_pair(axes,d['hold']['arrival']['reply'],frames,cfg['radii'])
    check(value['images'][:3]==raw['images'][:3] and not set(value['images'][3:]).intersection(raw['images']),
          'repeated observation')
    raw['ticks'].append(383)
    raw['images'].extend(value['images'][3:])
    raw['unpaired'] = []
    raw['observations'].append(dict(results=value['measurements'],missing=value['missing'],ms=value['ms']))
    return dict(record,approach=decisions(raw,cfg))


def predict(exp,pin):
    with patch.multiple(prior,setup=setup,trial=trial,one=one):
        prior.predict(exp,pin)


def field(exp,d,r,observed,files,folder,nodes,tcp,u):
    with patch.multiple(stress,trial=trial,verify_path=commands):
        original = {k:v for k,v in files.items() if k!=folder.name+'/'+EXTRA+'.npz'}
        f = stress.field(exp,d,r,observed,original,folder,nodes,tcp,u)
    raw = observed['separation']
    check(observed['approach']==decisions(raw,read(exp.SPEC)),'changed shadow')
    scheme = separation.schedule(exp.ID,files,folder.name)
    if EXTRA in d:
        check(scheme['unpaired']==[trial.HD_KEYS[-1]],'incomplete prior views')
        scheme['pairs'].append([scheme['unpaired'].pop(),EXTRA])
        f['final_ms'] = dual.shutter(d,r,files,folder.name,trial.HD_KEYS[-1],EXTRA,5)
    with source(folder,files):
        g = separation.grade(exp.ID,folder.name,raw,scheme)
    check(len(nodes)==len(tcp)==len(r['monitor']) and len(nodes)>=354 and
          not d['released'] and d['closures']==2 and r['dedicated']['exited'] and r['dedicated']['ports_free']
          and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in r['rcm']),
          'unverified closed return or simulator exit')
    arm = SLOTS.index(folder.name)
    targets = -np.cumsum(trial.ORDERS[arm])*.0125
    check(targets[5]==(-.20 if exp.ARM=='high' else .20) and
          targets[9]==(-.20 if exp.ARM=='high' else .10) and abs(targets[13]+.10)<1.e-12,'different paired path')
    err = []
    for j,step in enumerate(f['deep_trace']):
        xyz = tcp[352,:,:,3].copy()
        if j:
            xyz[1] += .001*targets[min((j-1)//2,13)]*u
        err.append((1000.*np.linalg.norm(tcp[353+j,:,:,3]-xyz,axis=1)).tolist())
    check(np.isfinite(err).all() and np.max(err)<=.01 and (len(tcp)<383 or
          np.array_equal(tcp[381],tcp[382])),'unconfirmed position or hold')
    f['origin'] = digest(nodes[352],tcp[352])
    f['prepared'] = digest(nodes[353],tcp[353])
    f['state'] = digest(nodes[:354],tcp[:354],r['monitor'][:354],r['tracking'][:354])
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
        wide = f['ids'][i+1] if i<4 else d[EXTRA]['digest']
        check(t==trial.HD_TICKS[i] and pred['images']==[f['hd'][i]['digest'],wide]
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
              and (not r['verified'] or f['motion']['holds']==[i+1 for i,v in enumerate(f['motion']['order']) if not v]
                   and f['final_ms']>0. and [x['tick'] for x in f['direction']]==[354,366,374,382,383]),'missing physical receipts')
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
