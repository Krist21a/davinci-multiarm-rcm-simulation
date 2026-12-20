"""Frozen comparison of the inner face and outer rim on 60 paired frames and 37 earlier controls."""
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np

import phase4_distal_diagnosis as prior
from phase4_distal_diagnosis import ROOT,DATA,HOME,exp,prev,study,read,sha,check,lock,emit,fingerprint
import phase4_rim_transfer_worker as worker
from phase4_rim_transfer_worker import transfer

ID = 'phase4_rim_transfer_v1'
OUT = DATA/ID
PIN = '5e9628426f9c195e7c94f51cb5938156979ff025edea2ff500fd864896d8ebfe'
MODES = ('baseline','response','rim_only','rim','paired')
STUDY = prev.base
CAL = STUDY.prior
EMPIRICAL = transfer.bind(STUDY.inside,projection=SimpleNamespace(
    bank=SimpleNamespace(measure=transfer.measure),CAL=transfer.projection.CAL))


def calibration():
    check(sha(CAL.CALIBRATION)=='2d46bf108a259d286cf2dadb9a1629bcb0ca23ceeb65630254a1a219ce236c98'
          and CAL.calibrate()['span']==transfer.projection.CAL,'changed preterminal calibration')
    sequences = [v[:4] for v in read(CAL.CALIBRATION)['samples']]
    groups = [[q['rim_px']-q['lip_px'] for v in g[1:] if v['wide']['surface']=='GAP'
               for q in v['wide']['measurement']['banks']] for g in sequences]
    check(list(map(len,groups))==[6,6,4,6],'unpaired calibration')
    widths = [float(np.median([v for j,g in enumerate(groups) if j!=i for v in g])) for i in range(-1,4)]
    quartiles = np.quantile(sum(groups,[]),[.25,.75]).tolist()
    check(tuple(widths)==transfer.THICKNESS and tuple(quartiles)==transfer.QUARTILES,'different wall scale')
    return dict(widths=widths,quartiles=quartiles)


def plan():
    cfg = prior.plan()
    p = HOME/prior.ID
    check(sha(p/'summary.json')==PIN==sha(prior.OUT/'summary.json') and
          read(p/'summary.json')['scores']==sha(p/'scores.json') and read(p/'start.json')==cfg,
          'unbound ablation')
    extra = [k for k in read(HOME/STUDY.ID/'scores.json') if k.endswith('/earlier')]
    check(len(extra)==37 and len(cfg['keys'])==60,'incomplete controls')
    paths = [Path(__file__),Path(worker.__file__),Path(transfer.__file__),CAL.CALIBRATION,CAL.CAL,
             Path(CAL.__file__),HOME/STUDY.ID/'scores.json']
    return dict(id=ID,parent=PIN,keys=cfg['keys']+extra,calibration=calibration(),modes=list(MODES),
        inputs={**cfg['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
        design='Development after 17-field diagnosis. One alternative neutral .70 response on the same '
        'p00 lattice, retaining the exact original 200 mm depth and raw veto. Compare old, gain only, '
        'rim only, uniform gain and rim, and paired optical routing. Route before network decoding only '
        'when both measured wall thicknesses fall outside the middle half of preterminal observations '
        'in the same direction. Use the median wall offset and four independent leave-one-group offsets. '
        'No per-image retry. Original inner face remains mandatory in both optical projections. Require '
        'all 47 complete pictures to give certified intervals covering nine, zero certifications on '
        'incomplete or shorter slits and independent narrow overlap on every recorded fifth review. '
        'If both variants work prefer the single fixed field. No motion, new trial or qualification.')


def packets():
    yield from prior.packets()
    known = read(HOME/STUDY.ID/'scores.json')
    for key in known:
        if not key.endswith('/earlier'):
            continue
        g,n,_ = key.split('/')
        folder,files,d,_ = prev.fields.load_slot(g,n)
        with patch.object(exp.sensor,'OUT',DATA/g),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
            def grab(tag,role,i):
                return exp.sensor.load(folder,role,i,'wide',d[tag]['frames'],files)[:2]
            pair = [grab('pair','arrival',1),grab('fourth','park',3)]
        check(list(map(fingerprint,pair))==known[key]['digests'],'changed earlier control')
        yield key,pair


def predict():
    cfg = plan()
    rows = {}
    sensor = prev.fields.prior.base.trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for key,pair in packets():
            pins = list(map(fingerprint,pair))
            report = ask(prev.WINDOW.FOCAL,pair)['after']
            check(pins==list(map(fingerprint,pair)) and key not in rows,'different image pair')
            for v in report['rows']:
                a = v['aperture']
                if a['sampled']:
                    counts = prev.sheet.prior.aperture(a,pair[1][1],.20)
                    check(counts['veto']==len(a['blocked']),'changed veto')
            rows[key] = dict(pins=pins,**report)
            if len(rows)%20==0:
                print('replayed',len(rows),flush=True)
    check(cfg==plan() and list(rows)==cfg['keys'],'changed design')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def choose(shot,mode):
    check(mode in MODES,'unsupported mode')
    if mode=='paired':
        mode = 'rim' if shot['departure'] else 'baseline'
    rim = mode in ('rim_only','rim')
    row = shot['rows'][int(mode in ('response','rim'))]
    proof = dict(row['rim' if rim else 'direct'],front=shot['front'])
    ok = (EMPIRICAL if rim else STUDY.inside)(proof)
    a = row['aperture']
    check(ok==proof['accepted'] and (not ok or a['sampled'] and not a['blocked'] and
          a['reason'] is None and row['mm'] is not None),'unsupported native projection')
    return proof.get('revised') if ok else None


def grade(rows):
    known = read(HOME/prior.ID/'scores.json')
    for key,r in rows.items():
        if key in known:
            baseline = known[key]
            check(baseline['pins']==r['pins'] and r['front']==baseline['front'],'wrong pair')
            for old,new in zip((baseline['rows'][prior.PRIMARY],baseline['rows'][5]),r['rows'],strict=True):
                check(old['aperture']['accepted']==new['direct']['accepted'] and old['network']==new['mm']
                  and old['aperture']['blocked']==new['aperture'].get('blocked',[]) and
                  old['original']==new['direct'].get('original') and
                  old['revised']==new['direct'].get('revised'),'different baseline decision')
        r['group'] = known[key]['group'] if key in known else 'earlier'
        if key.endswith('/fifth'):
            _,_,d = prior.archive.entry(key)
            v = d['fifth']
            narrow = v['narrow']['result']
            r.update(narrow=narrow.get('bounds_mm'),candidate=narrow['candidate'],
                     work=[v['work']['post_mm'],v['work']['mm'],narrow.get('mm')])
        for row in r['rows']:
            a = row['aperture']
            row['aperture'] = {k:a[k] for k in ('reason','sampled','blocked') if k in a}
    return rows


def summarize(rows,cfg):
    check(list(rows)==cfg['keys'] and cfg['calibration']==calibration(),'incomplete replay')
    ref = prior.control()
    summary = {}
    for mode in MODES:
        total = covered = partial = earlier = paired = agree = 0
        errors = []
        for key,r in rows.items():
            check(r['group']==ref.get(key,dict(group='earlier')).get('group','full') and
                  r['departure']==transfer.route(r['front']['banks']),'changed label or optical route')
            selected = choose(r,mode)
            if r['group']!='full':
                partial += int(bool(selected) and r['group']=='partial')
                earlier += int(bool(selected) and r['group']=='earlier')
                continue
            review = key.endswith('/fifth')
            paired += int(review)
            if not selected:
                continue
            lo,hi = selected['interval']
            total += 1
            covered += int(lo<=9.<=hi)
            errors.append(abs(selected['mm']-9.))
            if review:
                a,b = r['narrow']
                agree += int(r['candidate'] and max(a,lo)<=min(b,hi) and
                             all(abs(v-selected['mm'])<=.80 for v in r['work']))
        summary[mode] = dict(total=total,covered=covered,partial=partial,earlier=earlier,
            paired=paired,agree=agree,max_mm=max(errors,default=None),mean_mm=float(np.mean(errors)) if errors else None,
            passed=total==covered==47 and agree==paired==43 and not partial and not earlier)
    return dict(shots=len(rows),methods=summary,departures=sum(v['departure'] for v in rows.values()),
                selected=next((m for m in ('rim','paired') if summary[m]['passed']),None),
                authority=False,new_trials=0,qualification=False)


def score(pin):
    cfg = plan()
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'different predictions')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
