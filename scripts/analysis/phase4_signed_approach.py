"""Compare signed empirical envelopes and symmetric intervals on the same chronological samples."""
import argparse
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_approach_interval as original
from phase4_approach_interval import (HOME,ROOT,DATA,SLOTS,read,sha,check,emit,lock,eye,PRIMARY,NEW,
                                      cohorts,stream,grade)

ID = 'phase4_signed_approach_v1'
OUT = DATA/ID
PIN = '04db06a096197125d67deaf2616f4e9c3c2fd3aba7e33f35f016ccbac98b4178'


def plan():
    folder = HOME/original.ID
    cfg = original.plan()
    check(sha(folder/'summary.json')==PIN==sha(original.OUT/'summary.json')
          and sha(folder/'scores.json')==read(folder/'summary.json')['scores']
          and sha(folder/'lock.json')==read(folder/'summary.json')['lock']==sha(original.OUT/'lock.json')
          and lock(original.OUT)==read(folder/'lock.json') and cfg==read(folder/'start.json'),
          'unverified symmetric interval comparison')
    return dict(id=ID,comparison=PIN,program=sha(Path(__file__)),original=cfg,
        design='Retrospective ablation. Same samples, prior observations and motion requirements. '
        'Take both extrema of signed residuals, include zero and never drop an outlier. '
        'Check coverage for every tested interval, even if abstaining. Stress each evaluation '
        'by leaving out one additional calibration series and report any interval miss or false '
        'quiet. Do not accept this model for control. No changes to local vetoes or actuators.')


def envelope(data,series,cfg):
    fit = original.fit(data,series,cfg)
    if fit['radius'] is None:
        return None
    geometry = {x['geometry'] for _,_,x in stream(data[series])}
    images = {tuple(x['images']) for _,_,x in stream(data[series])}
    residuals = []
    for k in fit['groups']:
        for _,p,x in stream(data[k]):
            if not p or any(v['geometry'] in geometry or tuple(v['images']) in images for v in (p,x)):
                continue
            if eye.approaching(p['measured'],x['measured'],fit['radii']):
                residuals.append(x['truth']['mm']-x['measured'][PRIMARY])
    check(len(residuals)==fit['n'] and max(map(abs,residuals))==fit['radius'],'different calibration')
    return [min(0.,*residuals),max(0.,*residuals)]


def classify(previous,current,radii,limits):
    value = eye.classify(previous,current,radii,None)
    if (limits is None or value['original']!='unresolved' or not value['returning']
            or not value['direct']):
        return value
    check(len(limits)==2 and all(type(v) is float and abs(v)<float('inf') for v in limits)
          and limits[0]<=0.<=limits[1],'invalid signed limits')
    bounds = [current[PRIMARY]+v for v in limits]
    ok = all(eye.interval.direction(v)=='quiet' for v in bounds)
    label = 'quiet' if ok else 'unresolved'
    return dict(value,bound=dict(bounds=bounds,state=label),shadow=label,changed=ok)


def predict(data,cfg):
    table = {}
    for series,batch in data.items():
        limits = envelope(data,series,cfg)
        frames = {k:[] for k in SLOTS}
        for name,p,x in stream(batch):
            v = classify(p and p['measured'],x['measured'],cfg['radii'],limits)
            frames[name].append(dict(v,tick=x['tick'],images=x['images']))
        table[series] = dict(limits=limits,frames=frames)
    return table


def variants(data,cfg):
    return {held or 'all':predict(data,dict(cfg,calibration=[k for k in cfg['calibration'] if k!=held]))
            for held in (None,*cfg['calibration'])}


def summarize(results):
    ref = read(HOME/original.ID/'scores.json')
    cfg = read(HOME/original.ID/'start.json')
    check(list(results)==['all',*cfg['calibration']],'incomplete ablation')
    counts = {}
    for key,rows in results.items():
        for old,r in zip(ref,rows,strict=True):
            check(all(old[q]==r[q] for q in old if q not in ('changed','bounds','shadow','missed')),
                  'different experiment')
            z = r['bounds']
            check((z is None or len(z)==2 and z[0]<=r['primary']<=z[1]) and
                  r['missed']==bool(z and not z[0]<=r['actual']<=z[1]) and
                  r['changed']==bool(z and -.12<=z[0]<=z[1]<=.12),'wrong coverage')
        s = original.summarize(rows)
        counts[key] = dict(s['total'],current=s['groups'][NEW])
    return dict(modes=counts,stable=all(not c['missed'] and not c['false_added'] and
         c['current']['local_normal']>=2 for c in counts.values()),authority=False,
         qualification=False,independent_trials=0)


def run(pin):
    cfg,data = plan(),cohorts()
    predictions = variants(data,cfg['original'])
    if not pin:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
        emit(OUT/'predictions.json',predictions)
        emit(OUT/'lock.json',lock(OUT))
        print('seal',sha(OUT/'lock.json'),flush=True)
        return
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
          and predictions==read(OUT/'predictions.json') and not (OUT/'scores.json').exists(),'changed test')
    rows = {k:grade(data,table) for k,table in predictions.items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['modes']['all'],report['stable'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    run(parser.parse_args().score)
