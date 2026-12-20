"""Additional archived terminal images. Explicitly census duplicate images and repeated materials."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_slit_profile as study
from phase4_chain_replay import aligned
from phase4_slit_profile import ROOT,DATA,HOME,exp,read,sha,emit,check,lock,prev,optics,fingerprint

ID = 'phase4_slit_profile_archive_v1'
OUT = DATA/ID
PIN = '961e81ea1d700d5af513f909518dc013c04793f02530981dcdaa6fa96f4f44ab'
BATCHES = {f'phase4_visual_{group}_v{i}':group for group,numbers in
           (('chain',range(7,10)),('resume',range(2,16))) for i in numbers}


def plan():
    p = HOME/study.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(study.OUT/'summary.json') and
          s['scores']==sha(p/'scores.json') and read(p/'start.json')==study.plan(),'changed method')
    inputs = read(p/'start.json')['inputs']
    inputs[Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    source = Path(aligned.__file__)
    inputs[source.relative_to(ROOT).as_posix()] = sha(source)
    keys = []
    for group,section in BATCHES.items():
        q = HOME/group
        seal = sha(q/'lock.json')
        report = read(q/section/'summary.json')
        check(seal==sha(DATA/group/'lock.json')==report['physical'] and
              report['scores']==sha(q/section/'scores.json') and not report['qualification'],'different batch')
        for a in (q/'lock.json',q/section/'summary.json',q/section/'scores.json'):
            inputs[a.relative_to(ROOT).as_posix()] = sha(a)
        photos = read(q/'lock.json')
        for n in prev.SLOTS:
            if n+'/sweep/04_park_narrow.npz' in photos:
                keys.append(group+'/'+n+'/fifth')
    check(len(keys)==36 and set(keys).isdisjoint(read(p/'scores.json')),'incomplete archive')
    return dict(id=ID,parent=PIN,keys=keys,inputs=inputs,
        design='All 36 archived fifth shutters in chain 7 through 9 and resume 2 through 15. Known full '
        'outcomes only. No further partials. Retain both profile estimates including missing evidence. '
        'Compare maximum absolute tilt and dispersion separately with the previous five partials. '
        'Report exact repeated images and material states. No fitting or control authority.')


def entry(key):
    group,n,k = key.split('/')
    root = DATA/group
    files = read(root/'lock.json')
    path = root/n/'run.json'
    check(sha(path)==files[n+'/run.json'] and k=='fifth','unbound review')
    d = read(path)
    return files,root/n,d


def predict():
    cfg = plan()
    rows = {}
    for k in cfg['keys']:
        f,folder,d = entry(k)
        with patch.object(exp.sensor,'OUT',folder.parent),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
            wide = exp.sensor.load(folder,'park',4,'wide',d['fifth']['frames'],f)[:2]
        narrow = study.detail(k)
        pins = [fingerprint(x) for x in (wide,narrow)]
        values = optics.observe(wide,narrow)
        # V7 recorded the mapped network input. Always measure the archived native exposure.
        mapped = folder.parent.name=='phase4_visual_chain_v7'
        original = aligned.replay_pixels(*wide) if mapped else wide
        check(pins==[fingerprint(x) for x in (wide,narrow)] and fingerprint(original)==d['fifth']['wide_hash'],
              'mismatched optical frames')
        rows[k] = dict(pins=pins,profiles=values,mapped=mapped)
    check(cfg==plan(),'changed design')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def state(k):
    files,p,d = entry(k)
    t = d['fourth_park']['steps']-1
    check(sha(p/'support.npz')==files[p.name+'/support.npz'] and d['fifth']['stamp']==d['fourth_park']['stamp'],
          'unbound terminal material')
    with np.load(p/'support.npz',allow_pickle=False) as f:
        x = f['nodes'][t]
        check(x.shape==(14,24,3) and np.isfinite(x).all(),'unbound sheet')
        return sha256(x.astype('<f8').tobytes()).hexdigest()


def summarize(rows,cfg):
    check(list(rows)==cfg['keys'],'missing images')
    reference = read(HOME/study.ID/'scores.json')
    baseline = read(HOME/study.ID/'summary.json')['results']
    old = {tuple(v['pins']) for v in reference.values()}
    unique = {tuple(r['pins']) for r in rows.values()}
    result = {}
    for centre in optics.ORIGINS:
        values = []
        for k,r in rows.items():
            g,n,_ = k.split('/')
            score = read(HOME/g/BATCHES[g]/'scores.json')[n]
            check(r['mapped']==(g=='phase4_visual_chain_v7') and score['damage']['lost']==r['lost']==18 and score['damage']['exact'] and
                  score['visits']['fifth']['narrow']==r['narrow'] and len(r['state'])==64,'different label')
            if r['profiles']:
                v = r['profiles'][centre]
                check(v['summary']==optics.summarize(v['columns']),'changed profile')
                if v['summary']:
                    values.append(v['summary'])
        maximum = {k:max((abs(v[k+'_px']) for v in values),default=None) for k in ('tilt','spread')}
        bound = baseline[centre]['groups']['partial']
        ordered = {k:len(values)==len(rows) and x<bound[k][0] for k,x in maximum.items()}
        result[centre] = dict(measured=len(values),maximum=maximum,ordered=ordered)
    material = {r['state'] for r in rows.values()}
    return dict(shots=len(rows),unique_pairs=len(unique),overlap_pairs=len(unique&old),
                material=len(material),overlap_material=len(material&set(cfg['known_states'].values())),
                prior_candidates=sum(r['narrow']=='TARGET_CANDIDATE' for r in rows.values()),
                results=result,partial=0,authority=False,qualification=False,new_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and
          read(OUT/'lock.json')==lock(OUT) and not (OUT/'scores.json').exists(),'unbound optical archive')
    rows = read(OUT/'predictions.json')
    for k,r in rows.items():
        g,n,_ = k.split('/')
        grade = read(HOME/g/BATCHES[g]/'scores.json')[n]
        r.update(state=state(k),lost=grade['damage']['lost'],narrow=grade['visits']['fifth']['narrow'])
    known = {k:state(k) for k in read(HOME/study.ID/'scores.json') if k.endswith('/fifth')}
    report = summarize(rows,dict(cfg,known_states=known))
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed prediction')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,known_states=known,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
