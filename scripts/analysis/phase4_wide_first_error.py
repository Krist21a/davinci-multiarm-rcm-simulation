"""Attribute first-stroke errors in the complete offline range study. No actuation."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys

import numpy as np

import phase4_wide_standoff as prior
from phase4_wide_standoff import domain,trial,ROOT,HOME,read,sha,check,emit,SLOTS,PREVIOUS,ROLES,SETTINGS,MISSING
import phase4_wide_attribution as attribution

ID = 'phase4_wide_first_error_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = '5e10823386ae36bb371279d12a957074e8f35ed91c0fbc3ba056e811ba4cfd3b'
WORKER = ROOT/'scripts/learn/phase4_wide_first_worker.py'
PARTS = ('stations','physical','front','perspective','roundoff')
NAMES = [(k,n) for k in PREVIOUS for n in SLOTS if (k,n)!=MISSING]


def registration():
    parent = prior.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==parent
          and sha(BASE/'scores.json')==report['scores']
          and sha(BASE/'lock.json')==report['lock']==sha(prior.OUT/'lock.json')
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(prior.OUT/'predictions.json'))
          and attribution.bias.F==domain.F,'invalid range history')
    files = [Path(__file__),WORKER,Path(prior.__file__),Path(attribution.__file__),
             Path(attribution.bias.__file__),domain.prior.WORKER,
             *(BASE/(k+'.json') for k in ('summary','scores','start','lock'))]
    sources = parent['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,study=PIN,settings=parent['settings'],missing=list(MISSING),
                pairs=[list(x) for x in NAMES],parts=list(PARTS),
                design='Repeat all 24 conditions on every complete optical pair, including refusals. '
                       'No replacement or extrapolation for the interrupted slot. No qualification, '
                       'timing claims or new independent samples. No commands or reference commits. '
                       'Detached network sees just original RGB, noisy Z and focal length. Test both '
                       'original range-study geometry and restoration of all native depth returns with '
                       'the same prediction. Lock before comparison with prior outcomes or structure.',
                gates='Bind the crops and compare the raw action, reason, measurement and interval on '
                      'every previously observed call from these pairs. Never count a detached output '
                      'after refusal as a measurement. Score only the historical joint acceptances. '
                      'Require simultaneous structural support and verified three-row prefix. Match '
                      'the unique valid station pair to 0.0001 mm. Project row 3 columns 9/14 for '
                      'the centre and 11/12 for the lip proxy. Report any ambiguous result separately. '
                      'Decompose signed error in mm with closure to 1e-9, median and range by term. '
                      'No adjustment of the reader, clearance for motion or calibration on these cases.',
                new_families=0,qualification=False,authority=False)


def crops(images):
    return [tuple(np.ascontiguousarray(v[224:736,384:896]) for v in frame) for frame in images]


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    result = {}
    sensor = trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for k,n in NAMES:
            _,images = prior.history(k,n)
            frames = crops(images.values())
            pins = domain.fingerprint(frames)
            check(list(images)==list(ROLES) and len(set(pins))==2,'invalid input pair')
            observations = ask(domain.F,frames)
            check([s['setting'] for s in observations]==plan['settings']
                  and all(len(s['rows'])==2 for s in observations)
                  and pins==domain.fingerprint(frames),'invalid optical replay')
            result[k+'/'+n] = dict(source=pins,observations=observations)
            print('read',k,n,flush=True)
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def physical(k,n,log):
    folder = trial.DATA/k/n
    lock = read(HOME/k/'lock.json')
    for name in ('support.npz','result.json'):
        check(sha(folder/name)==lock[n+'/'+name],'unbound structure')
    scores = read(HOME/k/'audit/scores.json')[n]
    monitor = read(folder/'result.json')['monitor']
    check(scores['bite']['passed'] and scores['bite']['exact_three'] and scores['second']['matched']
          and scores['second']['prefix']==scores['bite']['edges']['prefix_rows']==3
          and monitor[-1]['time_s']==log['second']['stamp']==log['park']['stamp'],'wrong exposure or prefix')
    with np.load(folder/'support.npz',allow_pickle=False) as bundle:
        nodes = bundle['nodes']
    check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes[-1]).all(),'wrong proxy')
    R,t = trial.sensor.validate_camera(log['second'])
    return nodes[-1],dict(R=R,t=t)


def verify(original,obs,images,setting):
    check(obs['setting']==list(setting) and list(original) in (['pair'],list(ROLES))
          and len(obs['rows'])==2,'changed observation')
    for role,row in zip(ROLES,obs['rows'],strict=True):
        raw = prior.optics(*images[role],setting)
        check(row['crop']==domain.fingerprint(crops([raw]))[0],'different image window')
        if role in original:
            prev = original[role]
            ref = prev['row']
            check(prev['digest']==prior.host.optics.fingerprint(raw)
                  and row['capped']==dict(status=ref['raw_action'],reason=ref['reason'],
                                           mm=ref['s_hat_mm'],interval=ref['interval_mm']),
                  'different historical read')
        if setting[1]==.30:
            check(row['capped']==row['original'],'native control changed')


def grade(original,obs,images,setting,geometry):
    verify(original,obs,images,setting)
    before,after = obs['rows']
    entry = original['pair']['accepted']
    accepted = original.get('second',{}).get('accepted',False)
    check(entry==('second' in original) and entry==before['intact'],'different reference')
    capped,full = after['capped'],after['original']
    row = dict(entry=before['entry'],committed=entry,accepted=accepted,
               post=capped['reason'] or capped['status'],full=full['reason'] or full['status'],
               same=full==capped)
    if accepted:
        check(capped['status']=='BELOW_CERT' and capped['mm']==after['geometry_mm'],'non-numeric')
        row.update(mm=capped['mm'],interval=capped['interval'])
        try:
            row['components'] = attribution.explain(*geometry,after,3,row['mm'])
        except (ValueError,AssertionError) as exc:
            if str(exc)!='no unique match to measured geometry':
                raise
            row['ambiguous'] = True
    return row


def describe(rows):
    return {k:dict(min=min(v),median=median(v),max=max(v),median_abs=median(map(abs,v)))
            for k in (*PARTS,'total') if (v:=[r[k] for r in rows])}


def summary(data):
    check(list(data)==[k+'/'+n for k,n in NAMES] and all(len(v)==len(SETTINGS) for v in data.values()),
          'lost pair or setting')
    old = read(BASE/'scores.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'scores.json')==read(BASE/'summary.json')['scores'],
          'changed range scores')
    allrows,accepted,decomp = [],[],[]
    batches = {}
    for name,group in data.items():
        parts = []
        for i,row in enumerate(group):
            rec = old[i]['paths'][name]
            check(old[i]['setting']==list(SETTINGS[i]) and row['committed']==rec['pair']['accepted']
                  and row['accepted']==rec.get('second',{}).get('accepted',False)
                  and (not row['accepted'] or row['committed']),'altered reference history')
            allrows.append(row)
            if not row['accepted']:
                check(not any(k in row for k in ('mm','interval','components','ambiguous')),'unearned read')
                continue
            check(row['mm']==rec['second']['mm'] and row['interval']==rec['second']['interval']
                  and row['post']=='BELOW_CERT' and ('components' in row) != bool(row.get('ambiguous')),
                  'different measurement')
            accepted.append(row)
            if 'components' in row:
                p = row['components']
                check(p['stage']==3 and p['measured']==row['mm'] and p['total']==row['mm']-3.
                      and abs(sum(p[k] for k in PARTS)-p['total'])<1.e-9,'unaccounted error')
                decomp.append(p)
                parts.append(p)
        if parts:
            batches[name] = dict(n=len(parts),terms=describe(parts))
    check(len(accepted)==19 and sum(x['committed'] for x in allrows)==82,'lost history')
    return dict(pairs=len(data),missing=1,settings=len(SETTINGS),observations=2*len(allrows),
                matched=len(allrows)+sum(x['committed'] for x in allrows),
                refused=dict(Counter(x['entry'] for x in allrows if not x['committed'])),
                detached_post=dict(Counter(x['post'] for x in allrows if not x['committed'])),
                accepted=len(accepted),ambiguous=len(accepted)-len(decomp),
                covered=sum(x['interval'][0]<=3.<=x['interval'][1] for x in accepted),
                restored=dict(Counter(x['full'] for x in accepted)),unchanged=sum(x['same'] for x in accepted),
                terms=describe(decomp),batches=batches,
                segments=dict(Counter(str(x['segment']) for x in decomp)),
                largest=dict(Counter(max(PARTS,key=lambda k:abs(x[k])) for x in decomp)),
                new_families=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed optical replay')
    old = read(prior.OUT/'predictions.json')
    data = read(OUT/'predictions.json')
    check(list(data)==[k+'/'+n for k,n in NAMES],'different pairs')
    scores = {}
    for k,n in NAMES:
        log,images = prior.history(k,n)
        entry = data[k+'/'+n]
        check(entry['source']==domain.fingerprint(crops(images.values())),'changed exposure')
        geometry = physical(k,n,log)
        scores[k+'/'+n] = [grade(prev,obs,images,setting,geometry) for prev,obs,setting in
                          zip(old[k][n],entry['observations'],SETTINGS,strict=True)]
    report = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:v for k,v in report.items() if k!='batches'},flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
