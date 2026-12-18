"""Calibrate from nonterminal optical pairs, then compare independent, frozen fifth wide images."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_terminal_flanks as old
from phase4_terminal_flanks import (ROOT,HOME,DATA,read,sha,check,emit,lock,fields,paired,SLOTS,CAL)
import phase4_terminal_bank as bank

ID = 'phase4_terminal_bank_scale_v1'
OUT = DATA/ID
CALIBRATION = HOME/'phase4_wide_transfer_v1/calibration_refused.json'
TRIALS = fields.TRIALS+['phase4_visual_resume_v14','phase4_visual_resume_v15']
MODES = ('span','local','affine')
SOURCE = HOME/old.ID


def plan():
    check(sha(CALIBRATION)=='2d46bf108a259d286cf2dadb9a1629bcb0ca23ceeb65630254a1a219ce236c98'
          and sha(CAL)=='19f494421fa1d1f58ea366a5b8c505b33e2088b2fc66ff21a350f4b8425461a8'
          and read(SOURCE/'summary.json')['scores']==sha(SOURCE/'scores.json')
          and read(SOURCE/'start.json')==old.plan() and not read(SOURCE/'summary.json')['eligible'],
          'unbound prior study')
    paths = [Path(__file__),Path(bank.__file__),Path(old.__file__),Path(fields.__file__),
             CALIBRATION,CAL,SOURCE/'summary.json',SOURCE/'scores.json',old.SOURCE/'scores.json']
    for name in TRIALS:
        root = HOME/name
        report = read(root/'resume/summary.json')
        check(sha(root/'resume/scores.json')==report['scores'] and sha(root/'lock.json')==report['physical'],
              'unbound previous acquisition')
        paths.extend([root/'resume/scores.json',root/'resume/summary.json',root/'lock.json'])
    return dict(id=ID,trials=TRIALS,slots=SLOTS,methods=list(MODES),
        sources={**old.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
        design='Retrospective. Similar bank heights were observed among repeated terminal images. '
               'Use only the four original nonterminal optical sequences to estimate width-to-length '
               'transfer. Keep existing perspective gradient and projected optical line. No fifth '
               'measurement in fitting. Compare a scale through zero using all readable gaps, a '
               'scale through zero using the last pre-terminal pair in each sequence, and a free '
               'intercept on all pre-terminal gaps. Fit against remaining fraction of each narrow '
               'bank relative to its own intact reference, no geometry labels, no mount as feature. '
               'Freeze calibration and leave-one-pilot-out variants before reading terminal packets. '
               'Evaluate every V2-V15 fifth shutter plus all ten earlier controls, independently of '
               'old certificates. Require lower mean and worst error than the old wide reference '
               'on complete cuts, no incomplete estimate above 8.5 mm, no lost pairs, both V13 and '
               'V15 disjoint pairs recovered and higher coverage using the original half widths for '
               'sensitivity only. Evaluate all folds. No interval transfer or authority. Prior '
               'terminal data, base camera calibration, and repeated scenes are not blind validation.')


def sample(rows,gradient):
    data = []
    for sequence in rows:
        check(len(sequence)==4 and sequence[0]['wide']['surface']=='CONTINUOUS','wrong calibration length')
        start = np.array(sequence[0]['narrow_mm'])
        check(start.shape==(2,) and np.all((start>10.)&(start<13.5)),'missing intact reference')
        group = []
        for v in sequence[1:]:
            if v['wide']['surface']=='UNKNOWN' or v['narrow_mm'] is None:
                continue
            check(v['wide']['surface']=='GAP','unexpected calibration view')
            h = bank.extent(v['wide']['measurement']['banks'],gradient)
            target = 13.*np.array(v['narrow_mm'])/start
            check(target.shape==(2,) and np.all((target>0.)&(target<13.)),'wrong optical length')
            group.append(np.column_stack((h,target)))
        check(2<=len(group)<=3 and all(x[:,0].mean()>y[:,0].mean() for x,y in zip(group,group[1:])),
              'inconsistent calibration order')
        data.append(group)
    check(list(map(len,data))==[3,3,2,3],'changed nonterminal observations')
    return data


def fit(data,mode):
    check(mode in MODES and len(data) in (3,4),'different pilot count')
    pairs = np.vstack([g[-1] if mode=='local' else np.vstack(g) for g in data])
    x,y = pairs.T
    if mode=='affine':
        a,b = np.linalg.lstsq(np.column_stack((x,np.ones_like(x))),y,rcond=None)[0]
    else:
        a,b = (x@y)/(x@x),0.
    bank.length(x,(a,b))
    return [float(a),float(b)]


def calibrate():
    ref = read(CAL)
    data = sample([g[:4] for g in read(CALIBRATION)['samples']],ref['gradient'])
    return {m:dict(gradient=ref['gradient'],line=ref['line'],fit=fit(data,m),
                   folds=[fit(data[:i]+data[i+1:],m) for i in range(4)]) for m in MODES}


def packets():
    with patch.object(fields,'TRIALS',TRIALS):
        yield from old.packets()


def predict():
    info = plan()
    models = calibrate()
    rows = {}
    for key,(_,post) in packets():
        digest = paired.host.optics.fingerprint(post)
        reading = bank.read_frame(*post,models)
        check(paired.host.optics.fingerprint(post)==digest,'changed shutter')
        rows[key] = dict(digest=digest,**reading)
    check(info==plan() and models==calibrate() and len(rows)==38,'changed study')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',dict(models=models,rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def label(key,old_rows):
    name,slot = key.split('/')
    if name not in TRIALS:
        c = old_rows[key]
        check(c['archive'],'unverified controls')
        return dict(full=c['complete'],native=c['fields'][fields.REFERENCE],narrow=None,accepted=None)
    r = read(HOME/name/'resume/scores.json')[slot]
    v = r['visits']['fifth']
    check(v['wide']=='TARGET_CERT' and v['prefix']==9 and v['narrow']=='TARGET_CANDIDATE'
          and r['damage']['lost']==18 and not r['damage']['off_centre']
          and r['damage']['events'][-1]['exact'],'unverified terminal observation')
    return dict(full=True,native=[v['measurements'][2],*v['interval']],narrow=v['narrow_interval'],
                accepted=v['accepted'])


def metrics(rows,mode,fold=None):
    errors,partial = [],[]
    coverage = overlap = gained = lost = 0
    for key,r in rows.items():
        v = r['values'].get(mode)
        mm = (v['mm'] if fold is None else v['fold_mm'][fold]) if v else None
        if not r['full']:
            partial.append(mm)
            continue
        raw,lo,hi = r['native']
        if mode=='native':
            mm = raw
        check(mm is not None and 8.5<lo<=raw<=hi<10.5 and hi-lo<=.50,'missing or invalid control')
        errors.append(abs(mm-9.))
        half = (hi-lo)*.5
        coverage += int(abs(mm-9.)<=half)
        if r['narrow'] is None:
            continue
        x,y = r['narrow']
        ok = 8.5<mm-half and mm+half<10.5 and max(mm-half,x)<=min(mm+half,y)
        check(mode!='native' or ok==r['accepted'],'unreproduced original acceptance')
        overlap += int(ok)
        gained += int(ok and not r['accepted'])
        lost += int(not ok and r['accepted'])
    return dict(mae_mm=float(np.mean(errors)),worst_mm=float(max(errors)),covered=coverage,overlap=overlap,
                lost=lost,gained=gained,partial=partial,high=sum(x is not None and x>8.5 for x in partial))


def summarize(rows):
    previous = read(old.SOURCE/'scores.json')
    controls = read(SOURCE/'scores.json')
    keys = [n+'/'+k for n in TRIALS for k,v in read(HOME/n/'resume/scores.json').items() if 'fifth' in v['visits']]
    keys.extend(k for k,r in previous.items() if r['archive'])
    check(list(rows)==keys and len(keys)==38,'missing shutter')
    cal = calibrate()
    for k,r in rows.items():
        check(all(r[m]==v for m,v in label(k,previous).items()) and
              r['values']=={m:bank.measure(r['front']['banks'],c) for m,c in cal.items()},'wrong estimate')
        if k in controls:
            check(r['digest']==controls[k]['digest'],'wrong terminal packet')
        else:
            name,slot = k.split('/')
            check(r['front']==read(HOME/name/'resume/scores.json')[slot]['visits']['fifth']['distal']['front'],
                  'unbound recent aperture')
    check(sum(r['full'] for r in rows.values())==34 and sum(bool(r['narrow']) for r in rows.values())==28,
          'wrong denominator')
    baseline = metrics(rows,'native')
    stats = {m:dict(metrics(rows,m),folds=[metrics(rows,m,i) for i in range(4)]) for m in MODES}
    def better(s):
        return (not s['high'] and not s['lost'] and s['gained']==2 and s['covered']>baseline['covered']
                and all(s[k]<baseline[k] for k in ('mae_mm','worst_mm')))
    winners = [m for m,s in stats.items() if better(s) and all(map(better,s['folds']))]
    return dict(full=34,partial=4,resumed=28,slots=len(rows),native=baseline,methods=stats,
                calibration=cal,eligible=winners,qualification=False,authority=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed lock')
    info = read(OUT/'predictions.json')
    check(info['models']==calibrate(),'changed scale')
    rows,prev = info['rows'],read(old.SOURCE/'scores.json')
    for key,(_,post) in packets():
        check(rows[key]==dict(digest=paired.host.optics.fingerprint(post),**bank.read_frame(*post,info['models'])),
              'different image')
        rows[key].update(label(key,prev))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['native'],report['eligible'],flush=True)
    for k,v in report['methods'].items():
        print(k,{n:x for n,x in v.items() if n!='folds'},flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
