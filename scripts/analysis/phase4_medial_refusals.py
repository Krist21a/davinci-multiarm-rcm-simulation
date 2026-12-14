"""Attribute the fixed qualification refusals without fitting or changing the observer."""
from pathlib import Path
import argparse
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_medial_qualification as study
from phase4_medial_qualification import read,check,sha,put,pilot

PIN = '02ac06c4f86701a3aa60ff9b7738da87e6b555124594bf42e3953d927c292942'
sensor = pilot.sensor.surface


def one_miss_upper(n):
    """One-sided 95% binomial limit, conditional on iid trials with exactly one miss."""
    check(n>=2,'bad denominator')
    lo,hi = 0.,1.
    for _ in range(64):
        x = (lo+hi)/2
        if (1-x)**(n-1)*(1+(n-1)*x)>.05:
            lo = x
        else:
            hi = x
    return hi


def record(directory,case,locked,labels):
    name,slot = case['key'].split('/')
    source = directory/'pred'/(name+'.json')
    evidence = directory/'audit'/(name+'.json')
    check(sha(source)==locked[name] and sha(evidence)==labels[name],'changed first reading or grade')
    prediction = read(source)[slot]
    grade, = [r for r in read(evidence)['episodes'] if r['name']==slot]
    terminal = prediction['009_review']
    opt = terminal['optical']
    check(grade['actual']==case['actual'] and case['history'] and not case['candidate']
          and not terminal['late'] and terminal['ms']==grade['reviews'][-1]['ms'],'other refusal')
    result = dict(key=case['key'],guide_m=grade['band_m'],actual=case['actual'],wall=opt['wall'],
                  ms=terminal['ms'],structural=grade['damage'],support=grade['support'],
                  prediction_sha256=sha(source),audit_sha256=sha(evidence))
    if case['actual']=='FULL':
        check(opt['bound'] and opt['wall']=='FULL' and opt['head']=='clean' and
              case['bounds_mm']==opt['bounds_mm'] and opt['bounds_mm'][0]>9,'unexpected full refusal')
        return dict(result,reason='interval_above_nine',bounds_mm=case['bounds_mm'])
    check(case['head']=='unknown' and opt['wall']=='PARTIAL' and not opt['bound']
          and opt['mm'] is None,'unexpected partial refusal')
    job = read(study.PLAN)['groups']['qualification'][case['family']]['jobs'][slot]
    decoder = pilot.delta.Sequence(pilot.delta.dictionary(directory.parent/'dictionary'),job['seed'])
    folder = directory/name
    check(sha(folder/'acquired.json')==read(evidence)['acquired'] and
          sha(folder/'camera.zip')==read(folder/'acquired.json')['camera'],'archive changed')
    measurements = []
    with ZipFile(folder/'camera.zip') as z:
        for frame in pilot.delta.SHOTS:
            call = prediction[frame[:-4]]
            inputs = decoder.decode(z.read(slot+'/'+frame),frame,call['sha256'])
            if frame not in ('001_review.npz','009_review.npz'):
                continue
            check(pilot.delta.digest(inputs)==call['optical']['digest'],'wrong pixels')
            m = sensor.measure(*inputs)
            measurements.append(dict(frame=frame,digest=call['optical']['digest'],banks=m['banks']))
            if frame=='001_review.npz':
                ref = sensor.observe(*inputs)
                check(ref['status']=='BASELINE','missing baseline')
            else:
                check(sensor.observe(*inputs,ref)==dict(status='UNKNOWN'),'refusal not reproduced')
    base,end = [np.array([b['length_mm'] for b in item['banks']]) for item in measurements]
    progress = 13*(1-end/base)
    check(max(np.ptp(base),np.ptp(end))<=.45 and progress.min()>0 and np.ptp(progress)>.45,
          'wrong measurement attribution')
    return dict(result,reason='bank_progress_disagreement',measurements=measurements,
                progress_mm=progress.tolist(),difference_mm=float(np.ptp(progress)))


def diagnose(root):
    summary = read(root/'summary.json')
    check(sha(root/'summary.json')==sha(study.HOME/'summary.json')==PIN and
          not summary['qualification'] and summary['schedule']==sha(study.PLAN) and
          summary['predictions']==sha(root/'pred/lock.json') and summary['scoring']==sha(root/'audit/audit.json')
          and [b['misses'] for b in summary['bands']]==[0,1,0,0],'unsealed results')
    lock = read(root/'pred/lock.json')['files']
    audit = read(root/'audit/audit.json')['files']
    cases = [record(root,t,lock,audit) for t in summary['cases'] if
             t['head']=='unknown' or (t['actual']=='FULL' and not t['candidate'])]
    check(len(cases)==6 and sum(t['actual']=='PARTIAL' for t in cases)==1,'incomplete attribution')
    return dict(summary=PIN,source=sha(Path(__file__)),cases=cases,posthoc=True,qualification=False,
                online=False,one_miss_in_300_upper_95_if_iid=one_miss_upper(300))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    put(args.out,diagnose(args.root))
    print(sha(args.out))
