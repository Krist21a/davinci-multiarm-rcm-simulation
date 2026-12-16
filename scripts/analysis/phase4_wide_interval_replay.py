"""Post-hoc P1 wide calibration and interval evaluation. Images and optical history only until lock."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_wide_photometry as original
import phase4_native_gap_replay as gap
from phase4_native_gap_replay import read,sha,emit,rig,ROOT,require,KEYS,RECORD,optics
import phase4_wide_interval as angle
import phase4_wide_curve as curve

ID = 'phase4_wide_interval_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'
PRIOR = HOME/'phase4_wide_transfer_v1'
CAL = PRIOR/'calibration_refused.json'
PIN = '2d46bf108a259d286cf2dadb9a1629bcb0ca23ceeb65630254a1a219ce236c98'
SCALE = HOME/'phase4_wide_scale_v1/calibration.json'
SCALE_PIN = 'd0060275e021fc86b469ffa6d856a5b786d3a3e2136ca916cf4e099a39c0c94d'
SECOND = HOME/'phase4_first_review_pixels_v1'
PREVIOUS = HOME/'phase4_first_review_v2/audit'
EVIDENCE = HOME/original.ID
NEW = ('arrival','park')


def registration():
    sources = original.archives()
    lock = read(SECOND/'lock.json')
    require(sha(CAL)==PIN==sha(rig.DATA/PRIOR.name/CAL.name) and sha(SCALE)==SCALE_PIN
            and not read(CAL)['axis']['usable']
            and sha(EVIDENCE/'summary.json')=='7b2e7a38cbf8310b4992c32175f56e024569d9708f82920391d21afd75a587ea'
            and sha(SECOND/'summary.json')=='1585a070bdf6c0dc5904f005ab70158e3e49842b360ace3bb7f33967c5ffbe7e'
            and sha(SECOND/'lock.json')==read(SECOND/'summary.json')['lock']
            and lock['predictions']==sha(SECOND/'predictions.json') and lock['start']==sha(SECOND/'start.json')
            and read(SECOND/'summary.json')['reference']==sha(PREVIOUS/'scores.json'),
            'changed earlier cameras')
    sources.update(read(PRIOR/'start.json')['sources'])
    paths = [Path(__file__),Path(angle.__file__),Path(curve.__file__),Path(curve.first.__file__),
             Path(original.__file__),Path(gap.__file__),Path(original.host.__file__),
             CAL,SCALE,PRIOR/'start.json',EVIDENCE/'summary.json',PREVIOUS/'scores.json',
             *(SECOND/(k+'.json') for k in ('summary','lock','start','predictions'))]
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    require(all(sha(ROOT/k)==h for k,h in sources.items()),'different sources')
    return dict(id=ID,prior=PIN,scale=SCALE_PIN,sources=sources,slots=rig.NAMES,keys=KEYS,
                camera=original.host.parameters()[1],control_slots=list(read(SECOND/'start.json')['slots']),
                method='Known P1 development images only. Do not reuse the rejected linear coefficients. '
                       'Calibrate on the 19 usable pairs of the 20 older station-zero images. Fit one '
                       'monotone linear spline to individual bank heights after perspective correction '
                       'and simultaneous projected narrow chord lengths. Ten equal segments, derivative '
                       '0.10 to 0.70 mm/pixel, adjacent slope penalty 0.25. Extrapolate at minimum slope '
                       'up to 3 px. No fitted episode, band, stage or damage features. Leave out each '
                       'complete pilot in turn. No deployment or independent coverage claim.',
                criteria='Require RMS <=0.45 mm on the pooled data and each held pilot. Otherwise report '
                         'calibration refusal and issue no readings. Preserve all fixed-centre surface, '
                         'background, station, 1 mm measured-chord and 0.45 mm bilateral checks. Apply '
                         'the frozen projected optical line to each mean. Add the maximum held-pilot '
                         'metrology discrepancy to its existing approach or distal half-width. '
                         'Record each current exposure separately even after a refusal, without an action. '
                         'Require all 8 intact, 32 cut and 40 missing-background refusals, 28 complete '
                         'prefixes increasing within 0.80 mm of truth, both WORK and projected midpoint, '
                         'each interval covering truth, upper <9 at 3/5/7 mm. All four true 9 mm endpoints '
                         'require width <=0.50 strictly within (8.5,10.5). No such interval on any of '
                         'four partial endpoints. All reads <=200 ms. Independently check four recent '
                         'first bites with the same limits. Do not promote a new reading over a wide veto.',
                authority=False,qualification=False,new_families=0)


def calibrate(plan):
    original_samples = read(SCALE)
    samples = read(CAL)['samples']
    require([[pair['wide'] for pair in seq] for seq in samples]==original_samples['samples'],
            'different wide pilot')
    model = angle.calibration(samples,original_samples['axis']['gradient'],plan['camera'])
    require(model['counts']==[5,5,4,5],'missing pilot measurements')
    return model


def predict_pair(first,call,model,axis):
    if not model['usable']:
        return dict(status='CALIBRATION_REFUSED')
    try:
        if not (first['result']['bound'] and call['result']['bound']) or first['late'] or call['late']:
            return dict(status='BAD_PACKET')
        if first is call:
            angle.checked(first['result'],model,axis)
            curve.require(call['result']['surface']=='CONTINUOUS')
            return dict(status='REFERENCE')
        value = angle.measure(first['result'],call['result'],model,axis)
        return dict(status='MEASURED',**value)
    except angle.Unreadable:
        return dict(status='UNKNOWN')


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    axis = read(SCALE)['axis']
    model = calibrate(plan)
    emit(OUT/'calibration.json',model)
    results = dict(triplet={},recent={})
    records = read(RECORD/'start.json')['frames']
    with curve.channel() as camera:
        for name in rig.NAMES:
            rows = results['triplet'][name] = {}
            for key in KEYS:
                frame = records[name][key]
                arrays = gap.load(name,key,frame)
                camera.reset()
                start = perf_counter_ns()
                call = gap.observation(camera,arrays)
                if not rows:
                    first = call
                estimate = predict_pair(first,call,model,axis)
                elapsed = (perf_counter_ns()-start)*1.e-6
                rgb,z,valid = arrays
                keep = valid&(z<=.17)
                camera.reset()
                adverse = gap.observation(camera,(rgb,np.where(keep,z,np.float32(0.)),keep))
                rows[key] = dict(stamp=frame['stamp'],call=call,adverse=adverse,value=estimate,
                                 ms=elapsed,wide=optics.fingerprint(arrays[:2]))
    # The recent comparison reuses the actual sealed fixed-centre calls. It is not a new acquisition.
    for name,item in read(SECOND/'predictions.json')['fixed'].items():
        calls = item['frames']
        require(list(calls)==list(NEW),'missing fresh controls')
        first,last = (calls[k]['image'] for k in NEW)
        results['recent'][name] = predict_pair(first,last,model,axis)
    require(plan==registration(),'source changed')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','calibration','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def terminal(value):
    if value['status']!='MEASURED':
        return False
    lo,hi = value['interval_mm']
    return bool(8.5<lo<=value['mm']<=hi<10.5 and hi-lo<=.50)


def audit_point(value,target,others,last):
    if value['status']!='MEASURED' or target is None:
        return dict(accurate=False,covered=False,interval_ok=False)
    distance = value['mm']
    lo,hi = value['interval_mm']
    gap_mm = max(abs(x-distance) for x in others)
    error = abs(distance-target)
    accurate = error<=.80 and gap_mm<=.80 and last<distance
    covered = lo<=target<=hi
    admissible = terminal(value) if target==9 else hi<9.
    return dict(accurate=accurate,covered=covered,interval_ok=accurate and covered and admissible,
                error_mm=error,disagreement_mm=gap_mm)


def evaluate(rows,refs,before,model,axis):
    require(list(rows)==KEYS and len(refs)==5,'wrong sequence')
    first = rows[KEYS[0]]['call']
    last = 0.
    series = []
    for i,(key,ref) in enumerate(zip(KEYS,refs,strict=True)):
        row = rows[key]
        old = before[ref['key']]
        call,adverse,value = row['call'],row['adverse'],row['value']
        require(old['wide_digest']==row['wide'] and old['stamp']==row['stamp'] and old['wide_key']==key
                and ref['paired'] and ref['same'] and ref['narrow_ok'] and not old['wide']['accepted']
                and row['ms']>=call['elapsed_ms'] and value==predict_pair(first,call,model,axis),'changed readout')
        state = ref['state']
        partial = state==[8,8,9]
        require(state==[[0,3,5,7,9][i]]*3 or i==4 and partial,'unexpected prefix')
        surface = call['result'].get('surface','UNKNOWN')
        hit = gap.valid(call) and row['ms']<=200. and surface==('CONTINUOUS' if not i else 'GAP')
        control = gap.valid(adverse) and adverse['result'].get('surface')=='UNKNOWN'
        target = state[0] if i and not partial else None
        result = audit_point(value,target,[ref[k] for k in ('center','post','parked')],last)
        if value['status']=='MEASURED':
            last = value['mm']
        series.append(dict(result,state=state,surface=surface,digest=call['result']['digest'],
                           stamp=row['stamp'],ms=row['ms'],control_ms=adverse['elapsed_ms'],hit=hit,
                           control=control,partial=partial,window=terminal(value),value=value,
                           distance_mm=value.get('mm'),narrow=ref['narrow'],candidate=ref['candidate']))
    return series


def summarize(rows,recent,model):
    stats = gap.summarize(rows)
    complete = [s for seq in rows.values() for s in seq[1:] if not s['partial']]
    end = [seq[-1] for seq in rows.values()]
    partial = [r for r in end if r['partial']]
    full = [r for r in end if not r['partial']]
    n = sum(r['interval_ok'] for r in complete)
    stats.update(calibrated=model['usable'],references=sum(seq[0]['value']['status']=='REFERENCE'
                 for seq in rows.values()),covered=sum(r['covered'] for r in complete),
                 intervals=n,terminal_windows=sum(r['window'] for r in full),
                 partial_windows=sum(r['window'] for r in partial),
                 recent=sum(r['interval_ok'] for r in recent.values()))
    stats['passed'] = bool(stats['passed'] and stats['calibrated'] and stats['references']==8
                           and n==28 and stats['terminal_windows']==4 and not stats['partial_windows']
                           and stats['recent']==4)
    return stats


def score(pin):
    require(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
            {k:sha(OUT/(k+'.json')) for k in ('start','calibration','predictions')},'wrong prediction seal')
    plan = registration()
    model = read(OUT/'calibration.json')
    require(read(OUT/'start.json')==plan and calibrate(plan)==model,'changed calibration')
    predictions = read(OUT/'predictions.json')
    labels = read(RECORD/'scores.json')
    axis = read(SCALE)['axis']
    fresh = read(PREVIOUS/'scores.json')
    require(list(predictions['triplet'])==rig.NAMES and list(predictions['recent'])==
            list(fresh)==plan['control_slots'],'changed comparison')
    rows = {k:evaluate(seq,labels[k]['reviews'],read(gap.trial.OUT/(k+'.json')),model,axis)
            for k,seq in predictions['triplet'].items()}
    recent = {}
    for k,value in predictions['recent'].items():
        actual = fresh[k]
        require(actual['bite']['passed'] and actual['retraced']==3 and not actual['second']['accepted']
                and actual['second']['matched'] and all(x['passed'] for x in actual['parked'].values()),
                'different first cut')
        others = [p['mm'] for p in actual['parked'].values()]
        others.append(float(np.mean(actual['second']['bounds_mm'])))
        recent[k] = dict(audit_point(value,3,others,0.),value=value)
    totals = summarize(rows,recent,model)
    emit(OUT/'scores.json',dict(triplet=rows,recent=recent))
    emit(OUT/'summary.json',dict(totals,lock=pin,scores=sha(OUT/'scores.json')))
    print(model['fold_rms_mm'],model['radii_mm'],totals,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--score')
    args = cli.parse_args()
    score(args.score) if args.score else predict()
