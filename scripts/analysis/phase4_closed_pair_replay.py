"""Measure fourth-stage clearance with two independently calibrated optical ranges."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_visible_surface_replay as curved
from phase4_visible_surface_replay import (ROOT,HOME,DATA,SLOTS,TRAINING,read,sha,check,
                                          replay,previous,prior,local,rim)
from phase4_current_surface_replay import a,emit,first,STUDIES,KEYS,SHIFT,load_slot
import phase4_closed_pair as optical

ID = 'phase4_current_surface_v4'
OUT = DATA/ID
CONTROL = HOME/curved.ID
PIN = 'fa20376cce6c379935a83e0062835dccc5ed2337d6b46d60741d2f4efbb426ec'
TEST = previous.test_cases


def registration():
    old = read(CONTROL/'summary.json')
    plan = curved.registration()
    check(sha(CONTROL/'summary.json')==PIN and not old['passed']
          and old['scores']==sha(CONTROL/'scores.json') and old['lock']==sha(CONTROL/'lock.json')
          and read(CONTROL/'start.json')==plan,'changed material study')
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in
          (Path(__file__),Path(optical.__file__),CONTROL/'summary.json',CONTROL/'fit.json')})
    return dict(plan,id=ID,material=PIN,design=plan['design']+
        ' Keep that exact material fit. Use the other two closed third-stage frames of each V6 '
        'trajectory to calibrate a single constant signed axial metal offset against recorded '
        'encoder poses at the same blade orientation setting. No evaluation input or mount '
        'identifier in either fit. Retain original and revised tip checks, surface and raw '
        'clearances, target and direction tests. Test both original and revised readings at '
        'full displacement. Record camera gap errors against material and encoder independently '
        'and require lower pooled mean absolute gap error than the raw reader.')


def calibrate():
    fit = prior.training()
    check(fit==read(CONTROL/'fit.json'),'different surface calibration')
    examples = {}
    model = first.reach.constants()[0]
    constants = first.archive.constants()
    for slot in SLOTS:
        folder,files,d,station = load_slot(TRAINING,slot)
        cycle = d['cycles']['2']
        for key in a.tags(2)[2:4]:
            with patch.dict(replay.old.host.packet.VIEWS,work=local.window.VIEW):
                arrays = replay.old.frame(folder,key,files[slot+'/'+key+'.npz'])
            for im in arrays:
                im.flags.writeable = False
            digest = replay.old.optics.fingerprint(arrays)
            row = d[key]
            frame = cycle['images'][key]
            o = a.path.observe(frame,row,station,model,'near')
            check(o['digest']==digest and o['prefix']==5 and cycle['hold'][key]['timing']['functional']
                  and rim.observe(arrays,constants)['chart']==frame['result']['chart'],
                  'wrong metal exposure')
            err = float(1000*((o['tip']-model.pose(o['q'])[:,3])@o['v']))
            examples[slot+'/'+key] = dict(digest=digest,error_mm=err)
    all_samples = [*fit['examples'].values(),*examples.values()]
    check(len({x['digest'] for x in all_samples})==16,'overlapping calibration')
    bias = float(np.mean([x['error_mm'] for x in examples.values()]))
    check(abs(bias)<=.15,'excessive metal correction')
    return dict(material=fit,metal=dict(bias_mm=bias,examples=examples))


def compare(obs,measures,model,start,end,ref,axes,bias):
    initial = TEST(obs,measures,model,start,end,ref,axes)
    try:
        revised = [optical.correct(o,m,bias,start[:,3])
                   for o,m in zip(obs[2:],measures,strict=True)]
    except ValueError:
        return [dict(c,surface=False,interval=False) for c in initial]
    # Keep the original front for TEST. It applies the full measured surface offset at each shift.
    corrected = obs[:2]+[dict(o,tip=x['tip']) for o,x in zip(obs[2:],revised,strict=True)]
    tests = TEST(corrected,measures,model,start,end,ref,axes)
    for test,old in zip(tests,initial,strict=True):
        test['raw'] = old['raw']
        for o in obs[2:]:
            pose = start.copy()
            pose[:,3] = o['tip']
            raw = o['front']-.001*test['shift']*o['v']
            if a.path.clearance(model,pose,raw,o['v'])<.40:
                test.update(surface=False,interval=False)
    return tests


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    with patch.object(rim.sensor,'estimate',rim.estimate):
        fit = calibrate()
        emit(OUT/'fit.json',fit)
        model,constants = first.reach.constants()[0],first.archive.constants()
        with (patch.object(previous.optical,'observe',partial(local.observe,bias=fit['material']['bias_mm'])),
              patch.object(previous,'test_cases',partial(compare,bias=fit['metal']['bias_mm']))):
            cases = {s+'/'+k:previous.predict_one(s,k,model,constants) for s in STUDIES for k in SLOTS}
    check(plan==registration(),'changed comparison')
    emit(OUT/'predictions.json',dict(fit=sha(OUT/'fit.json'),cases=cases))
    emit(OUT/'lock.json',replay.lock(OUT))
    print('fit',fit['metal']['bias_mm'],'seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    report = previous.summarize(rows)
    shots = [s for row in rows.values() for s in row.get('shots',[])]
    def mae(field):
        errors = [abs(s[field]-s['actual_mm']) for s in shots if field in s]
        return float(np.mean(errors)) if errors else None
    errors = {k:mae(k) for k in ('raw_gap_mm','gap_mm','calibrated_gap_mm')}
    if len(shots)!=38 or errors['calibrated_gap_mm'] is None or errors['calibrated_gap_mm']>=errors['raw_gap_mm']:
        report.update(passed=False,eligible_methods=[])
    return dict(report,gap_mae_mm=errors)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    item = read(OUT/'predictions.json')
    with patch.object(rim.sensor,'estimate',rim.estimate):
        fit = calibrate()
    check(item['fit']==sha(OUT/'fit.json') and read(OUT/'fit.json')==fit,'different calibration')
    used = {x['digest'] for f in fit.values() for x in f['examples'].values()}
    check(not used.intersection(x['digest'] for case in item['cases'].values()
          for x in case.get('shots',[])),'repeated calibration input')
    path = DATA/'phase4_diagnostic_isolated_v1/transfer.json'
    check(sha(path)==registration()['comparison'],'changed comparison')
    control = read(path)['cases']
    baseline = read(CONTROL/'scores.json')
    model = first.reach.constants()[0]
    rows = {}
    for key,pred in item['cases'].items():
        row = rows[key] = previous.grade(*key.split('/'),pred,model,control[key])
        if not row:
            continue
        check(row['shots']==baseline[key]['shots'],'changed material estimates')
        folder,files,d,station = load_slot(*key.split('/'))
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            v = z['v']
        for shot in row['shots']:
            if 'error' in shot:
                continue
            tag = shot['key']
            o = a.path.observe(d['cycles']['3']['images'][tag],d[tag],station,model,'near')
            shot['calibrated_gap_mm'] = float(shot['gap_mm']+fit['metal']['bias_mm']*(o['v']@v))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
