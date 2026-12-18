"""Does the same-frame material surface guard transfer to the third opening? Replay only."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_third_metal as previous
from phase4_third_metal import (ROOT,HOME,DATA,check,read,emit,sha,lock,STUDIES,SLOTS,KEYS,SHIFTS,
                                cue,chain,replay,optical,first,FITS)
from phase4_surface_channel import MATERIAL_MM

ID = 'phase4_third_face_v1'
OUT = DATA/ID
SOURCE = HOME/previous.ID
PIN = '9a17da7fe2a7dcfd1fb5d9ca8b7f1b68810d7b838235d16ac6a203e0412cbe05'


def plan():
    old = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and old['scores']==sha(SOURCE/'scores.json')
          and read(SOURCE/'start.json')==previous.plan() and old['lock']==sha(SOURCE/'lock.json')
          and read(FITS[0])['material']['bias_mm']==MATERIAL_MM,'different third comparison')
    files = [Path(__file__),SOURCE/'summary.json',SOURCE/'scores.json',SOURCE/'lock.json',
             Path(sys.modules[optical.cues.surface.__module__].__file__)]
    return dict(id=ID,parent=PIN,slots=SLOTS,trials=STUDIES,shifts=list(SHIFTS),
        sources={**previous.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='After observing a shifted false acceptance shared by all methods in the staged '
               'metal study, transfer the existing fourth-stage quadratic face check, including '
               'both retired V6 calibrations, without refit or selection. Repeat the third shot '
               'comparison on all available pairs, unchanged wall and encoder vetoes. Compare '
               'distal only and corroboration by the second blade band. Require all views to '
               'support each material and blade estimate. No imputation. Same 3D targets, '
               'motion, axes, clearance, displaced tests and actual physical labels. Require '
               'full support, lower mean absolute face gap error than raw, no lost original '
               'approvals, a gain with a correct frozen sweep and zero invalid start approvals. '
               'No motion, authority or new independent qualification data.')


def face_delta(m):
    raw,fitted,flank = m['ranges']
    delta = float(fitted-raw-MATERIAL_MM)
    check(m['prefix']==5 and m['consistent'] and 0.<=m['disagreement_mm']<=.40 and
          abs(delta)<=.40 and np.isfinite([raw,fitted,flank]).all() and 0.<=m['sigma_mm']<.4,
          'unsupported material face')
    return dict(delta_mm=delta,sigma_mm=m['sigma_mm'],rays=m['rays'],raw_mm=raw,
                face_mm=fitted-MATERIAL_MM,projection_mm=fitted-flank)


def predict_one(name,slot,model,limits,constants,history):
    entry = previous.inputs(name,slot,model,constants)
    check(bool(entry)==bool(history),'changed stages')
    if entry is None:
        return {}
    d,station,shots = entry
    folder,files,_,_ = previous.load_slot(name,slot)
    check(shots==history['shots'],'changed tool cues')
    face = {}
    for k,s in shots.items():
        with patch.dict(replay.old.host.packet.VIEWS,work=optical.window.VIEW):
            packet = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for v in packet:
            v.flags.writeable = False
        digest = replay.old.optics.fingerprint(packet)
        check(digest==s['digest'],'different frame')
        try:
            m = face_delta(optical.cues.observe(packet,constants))
        except (ValueError,ArithmeticError,IndexError,np.linalg.LinAlgError) as e:
            face[digest] = dict(error=type(e).__name__)
        else:
            check('evidence' in s and abs(m['projection_mm']-s['evidence']['projection_mm'])<1.e-7,
                  'different blade profile')
            face[digest] = m
    index = {r['digest']:r for r in shots.values()}
    base = chain.path.pair
    def face_pair(*args):
        views = base(*args)
        for v in views:
            if v['digest'] in face:
                item = face[v['digest']]
                check('delta_mm' in item,'missing face')
                v['front'] = v['front']+.001*item['delta_mm']*v['v']
        return views
    trials = []
    with patch.object(chain.path,'pair',face_pair):
        for old in history['tests']:
            verdicts = {}
            for mode in ('distal','flank'):
                wall = old['decisions'][mode]
                if not wall['ok']:
                    verdicts[mode] = False
                    continue
                result = previous.attempt(d,station,index,model,limits,mode,old['shift'])
                check(not result['ok'] or result['end']==wall['end'],'changed command')
                verdicts[mode] = result['ok']
            trials.append(dict(shift=old['shift'],distal=verdicts['distal'],
                joint=all(verdicts.values()) and all(r['comparison']['consistent'] for r in shots.values())))
    return dict(face=face,tests=trials)


def predict():
    info = plan()
    check(sha(previous.OUT/'lock.json')==read(SOURCE/'summary.json')['lock']
          and read(previous.OUT/'lock.json')==lock(previous.OUT),'unsealed optical predecessor')
    history = read(previous.OUT/'predictions.json')
    model,limits,_ = first.reach.constants()
    constants = first.archive.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {key:predict_one(*key.split('/'),model,limits,constants,v) for key,v in history.items()}
    check(plan()==info,'changed configuration')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    baseline = read(SOURCE/'scores.json')
    check(list(rows)==list(baseline),'different trial order')
    modes = {m:dict(accepted=0,gained=0,lost=0,false_accepts=0,wrong_gains=0) for m in ('distal','joint')}
    errors = {k:[] for k in ('raw','wall','face')}
    views = pairs = bad = 0
    for key,item in rows.items():
        old = baseline[key]
        check(bool(item)==bool(old),'different coverage')
        if not item:
            continue
        pairs += 1
        check(list(item['face'])==[s['digest'] for s in old['shots'].values()],'different frame order')
        complete = True
        for s in old['shots'].values():
            views += 1
            m = item['face'][s['digest']]
            if 'error' in m:
                complete = False
                continue
            check(abs(m['raw_mm']-s['raw_gap_mm'])<1.e-6 and
                  abs(m['face_mm']-m['raw_mm']-m['delta_mm'])<1.e-6,'different surface')
            for name,x in (('raw',m['raw_mm']),('wall',m['raw_mm']+cue.METAL_MM),
                           ('face',m['face_mm']+cue.METAL_MM)):
                errors[name].append(abs(x-s['actual_gap_mm']))
        for x,t,ref in zip(SHIFTS,item['tests'],old['tests'],strict=True):
            check(t['shift']==x==ref['shift'] and (not t['joint'] or t['distal'])
                  and (not t['distal'] or (complete and ref['decisions']['distal']['ok']))
                  and (not t['joint'] or (ref['decisions']['flank']['ok'] and all(
                       r['comparison']['consistent'] for r in old['shots'].values()))),'missing veto')
            bad += int(not ref['valid'])
            for name,stats in modes.items():
                ok,raw = t[name],ref['decisions']['raw']['ok']
                stats['false_accepts'] += int(ok and not ref['valid'])
                if not x:
                    stats['accepted'] += int(ok)
                    stats['gained'] += int(ok and not raw)
                    stats['lost'] += int(raw and not ok)
                    stats['wrong_gains'] += int(ok and not raw and not old['preview']['ok'])
    mae = {k:float(np.mean(v)) if v else None for k,v in errors.items()}
    count = len(errors['face'])
    for s in modes.values():
        s['eligible'] = bool(count==views and count and bad and mae['face']<mae['raw'] and s['gained']
                             and not (s['lost'] or s['wrong_gains'] or s['false_accepts']))
    return dict(slots=len(rows),pairs=pairs,views=views,supported=count,invalid=bad,mae_mm=mae,
                methods=modes,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed predictions')
    rows = read(OUT/'predictions.json')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
