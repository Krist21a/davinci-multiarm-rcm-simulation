"""Explain far-edge visibility loss from registered images only. No new controller or action."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_arrival as source
from phase4_field_arrival import ROOT,HOME,DATA,trial,previous,view,sha,read,emit,check,SLOTS,task
from phase4_work_chart_v3 import calibrated,landmark,prior as chart
from phase4_work_channel import calibration

ID = 'phase4_field_span_v1'
OUT = DATA/ID
KEYS = task.paired.KEYS
SETS = (previous,trial)


def span(arrays,axis,lo,hi):
    rgb,z,valid = arrays
    du,depth = np.meshgrid(np.arange(lo,hi+1),np.arange(1,8))
    x,y = axis.pixels(du,depth)
    check(x.min()>=0 and x.max()<1920 and y.min()>=0 and y.max()<1440,'outside full sensor')
    ok = chart.face(rgb[y,x])&valid[y,x]&np.isfinite(z[y,x])
    check(ok.any(),'no measured face')
    width = int(np.ptp(du[ok]))
    return dict(lo=int(du[ok].min()),hi=int(du[ok].max()),coverage=float(ok.mean()),span_px=width)


def inspect(arrays,constants):
    offsets,fit = constants
    a = chart.datum(*arrays,36)
    current = span(arrays,a,-238,142)
    wider = span(arrays,a,-340,204)
    result = calibrated(*arrays,offsets,fit)
    key = landmark(result) if result.get('observed') else None
    try:
        chart.far_axis(*arrays,a)
        axis = True
    except chart.Unreadable:
        axis = False
    return dict(axis=axis,primary=current,diagnostic=wider,
                prefix=key['prefix'] if key else None,digest=source.camera.optics.fingerprint(arrays))


def summarize(rows):
    check(list(rows)==[m.ID for m in SETS],'unknown draw')
    missing = {}
    seen = {}
    for name,group in rows.items():
        check(list(group)==list(SLOTS),'incomplete mounts')
        for n,points in group.items():
            check(list(points)==list(KEYS),'wrong camera order')
            for k,p in points.items():
                label = n+'/'+k
                a,b = p['primary'],p['diagnostic']
                for s in (a,b):
                    check(0.<=s['coverage']<=1. and s['span_px']==s['hi']-s['lo']>=0,'wrong measured span')
                check(b['lo']<=a['lo'] and b['hi']>=a['hi']
                      and (not p['axis'] or a['coverage']>.82 and a['span_px']>=360)
                      and (p['prefix'] is None or p['axis']),'unearned axis')
                seen.setdefault(label,set()).add(p['digest'])
                if p['prefix']!=5:
                    missing.setdefault(label,[]).append(dict(draw=name,axis=p['axis'],coverage=a['coverage'],
                                                            width=a['span_px'],extended=b['span_px']))
    check(all(len(s)==2 for s in seen.values()),'reused depth')
    return dict(views=len(seen),exposures=2*len(seen),missing=missing,
                failures=sum(len(v) for v in missing.values()),authority=False,qualification=False,
                independent_trials=0)


def run():
    check(not OUT.exists(),'refuse overwrite')
    files = [Path(__file__),Path(chart.__file__),Path(task.eyes.work.chart.__file__),Path(view.__file__)]
    inputs = {f.relative_to(ROOT).as_posix():sha(f) for f in files}
    rows = {}
    for module in SETS:
        folder = HOME/module.ID
        h = sha(folder/'field/summary.json')
        raw = module.OUT/'lock.json'
        check(h==sha(module.OUT/'field/summary.json') and sha(raw)==read(folder/'field/summary.json')['physical']
              and h==(read(trial.SPEC)['previous'] if module is previous else '86f9b1d56f45b1a3eabc15c08485335135c4f3f1cc07a8221ca5ac3e1264c02f'),'different field archive')
        inputs[(folder/'field/summary.json').relative_to(ROOT).as_posix()] = h
        lock = read(raw)
        group = rows[module.ID] = {}
        with patch.object(view,'trial',module):
            for n in SLOTS:
                points = group[n] = {}
                d = read(source.verified_file(module.OUT,n,lock,'run.json'))
                for k in KEYS:
                    arrays = view.image(n,k,'native',lock)
                    item = points[k] = inspect(arrays,calibration(list(module.first.archive.constants())))
                    check(item['digest']==d[k+'_native']['digest'],'changed WORK')
    report = summarize(rows)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'scores.json',dict(rows=rows))
    emit(OUT/'summary.json',dict(report,inputs=inputs,scores=sha(OUT/'scores.json'),
        design='Descriptive replay, same four earlier mounts, two registered depth draws. '
        'One fixed and one extended mask. Width across measured columns, no reacquisition or new proposal.'))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    run()
