"""Uncertainty under calibrated scale changes on authentic intact and post-cut RGB-D frames."""
from pathlib import Path
import sys

import numpy as np

import phase4_preload_noise as noise
import phase4_left_visibility_dynamics as mechanical
import phase4_reference_adapter as archive
import phase4_reference_scales as model
from phase4_preload_noise import base,window,OLD,NEW,ROOT,HOME,DATA,read,sha,check,emit,lock,sensor,WINDOW

ID = 'phase4_reference_scales_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_reference_scales_worker.py'
ARCHIVE = HOME/archive.ID
PINS = ('d6ff43c85142d8d4187236ff012c19b5630a9fe0e80a96536ee094ef53afae43',
        'e9d7122e7d3c9bde6beeba404a5b65d466ecfcba7b1eef77be684522064b810c','e2d19d392f426683ed2e073ecf9acdd4cd94edae4177fbc9395c299c1e7cf1f7')
METHODS = ['small','near_small','native','near_large','large','pooled']
GROUPS = ('earlier','baseline','candidate','cut')


def plan():
    files = [Path(__file__),WORKER,Path(model.__file__),base.WORKER]
    for group,pin in zip((archive,window,mechanical),PINS,strict=True):
        folder = HOME/group.ID
        report = read(folder/'summary.json')
        check(sha(folder/'summary.json')==pin and report['scores']==sha(folder/'scores.json')
              and report['lock']==sha(folder/'lock.json'),'different comparison')
        files.extend([Path(group.__file__),folder/'summary.json',folder/'scores.json',folder/'lock.json'])
    source = read(ARCHIVE/'scores.json')
    check(list(source)==archive.KEYS and len(source)==92 and sum(map(len,source.values()))==259
          and len(window.CASES)==24 and window.plan()==read(HOME/window.ID/'start.json'),
          'changed sample')
    keys = [k+'/'+tag for k,g in source.items() for tag in g]+window.CASES
    check(len(keys)==len(set(keys))==283,'duplicate case')
    sources = {**base.plan()['sources'],**{f.relative_to(ROOT).as_posix():sha(f) for f in files}}
    return dict(id=ID,keys=keys,parents=list(PINS),sources=sources,methods=METHODS,scales=list(model.SCALES),
        design='Development comparison only. Use the same 259 historical challenges, 20 V16 frames and '
               'four V5 initial frames. Each frame tested as an intact self-pair. Calibrate five scales '
               'around the original optical centre. RGB bilinear, depth nearest for network input only. '
               'Reproject heatmaps, masks and vector fields to the original rays, with native outputs '
               'outside support. Equal-mean aligned logits and flow before any decision, no per-frame '
               'selection. Evaluate all original geometric tests on the captured depth. Compare the '
               'fixed pooled branch against native, single scales diagnostic only. Quantify disagreement '
               'as RMS pixel spread over five detections for the first six bank points, and count the '
               'supporting scales. Require all native initial outcomes and every negative intact veto '
               'reproduced. Require zero false intact, zero lost initial positives and improvement on '
               'the new grasp before further testing. Same views repeated across scales never count as '
               'independent samples. No motion, camera update, qualification or online fallback.')


def images():
    for key in archive.KEYS:
        for tag,_,image in archive.observations(key):
            yield key+'/'+tag,image
    for name in window.CASES:
        key,tag = name.rsplit('/',1)
        yield name,window.image(*base.history(key),tag)[0]


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    pending,rows = [],{}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for key,image in images():
            check(key==spec['keys'][len(rows)+len(pending)],'unexpected image order')
            pending.append((key,image))
            if len(pending)==2:
                values = ask(WINDOW.FOCAL,[item[1] for item in pending])
                for (k,pixels),item in zip(pending,values,strict=True):
                    rows[k] = dict(item,digest=sensor.optics.fingerprint(pixels))
                pending.clear()
                if len(rows)%40==0:
                    print('frames',len(rows),flush=True)
        check(len(pending)==1,'missing final frame')
        key,image = pending[0]
        a,b = ask(WINDOW.FOCAL,[image,image])
        check(a==b,'unstable final repeat')
        rows[key] = dict(a,digest=sensor.optics.fingerprint(image))
    check(spec==plan() and list(rows)==spec['keys'],'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def describe(row):
    preds = row['predictions']
    points = np.asarray(row['points'])
    check(len(preds)==6 and points.shape==(6,12,2) and np.isfinite(points).all()
          and all(p['origin']==preds[2]['origin'] for p in preds),'different rays')
    enough = []
    for p in preds:
        base.explain(p['stations'])
        enough.append(all(s['valid'] for s in p['stations'][:3]))
        check(not p['uncut'] or enough[-1],'unbound decision')
    xy = points[:5,:6]
    rms = np.sqrt(np.mean(np.sum((xy-xy.mean(0))**2,axis=-1),axis=0))
    return dict(digest=row['digest'],intact=[p['uncut'] for p in preds],valid=enough,
                cell_rms_px=rms.tolist(),support=sum(enough[:5]))


def grade(raw):
    check(list(raw)==plan()['keys'],'missing cases')
    historical = read(ARCHIVE/'scores.json')
    newer = read(HOME/window.ID/'scores.json')
    initial = read(HOME/base.ID/'scores.json')
    rows = {}
    for key,row in raw.items():
        parent,tag = key.rsplit('/',1)
        if parent in historical:
            ref = historical[parent][tag]
            check(ref['expected']==(tag=='pair'),'wrong historical stage')
            native = ref['raw']=='UNCUT'
            group = 'earlier' if tag=='pair' else 'cut'
        else:
            ref = newer[key]
            native = ref['accepted'][4]
            group = ('baseline' if parent.startswith(OLD+'/') else 'candidate') if tag=='pair' else 'cut'
            if tag=='pair':
                check(all(initial[parent][k]==v for k,v in row['predictions'][2].items()),
                      'different original station history')
        d = describe(row)
        check(row['digest']==ref['digest'] and d['intact'][model.NATIVE]==native,'different original decision')
        rows[key] = dict(d,group=group)
    return rows


def summarize(rows):
    check(list(rows)==plan()['keys'],'incomplete panel')
    groups = {}
    for key in GROUPS:
        subset = [v for v in rows.values() if v['group']==key]
        for row in subset:
            check(len(row['intact'])==len(row['valid'])==6 and len(row['cell_rms_px'])==6
                  and all(type(y) is type(x) is bool and (not x or y)
                          for x,y in zip(row['intact'],row['valid'],strict=True))
                  and np.isfinite(row['cell_rms_px']).all() and min(row['cell_rms_px'])>=0.
                  and row['support']==sum(row['valid'][:5]),'invalid confidence')
        counts = {method:sum(v['intact'][i] for v in subset) for i,method in enumerate(METHODS)}
        groups[key] = dict(n=len(subset),intact=counts,unique_images=len({v['digest'] for v in subset}),
            lost=sum(v['intact'][2] and not v['intact'][5] for v in subset),
            gained=sum(not v['intact'][2] and v['intact'][5] for v in subset),
            median_rms_px=float(np.median([np.mean(v['cell_rms_px']) for v in subset])))
    check([groups[k]['n'] for k in GROUPS]==[92,4,4,183]
          and [groups[k]['intact']['native'] for k in GROUPS]==[92,4,1,0],'changed baseline')
    return dict(groups=groups,images=len(rows),unique_images=len({v['digest'] for v in rows.values()}),
                eligible=not groups['cut']['intact']['pooled'] and not any(g['lost'] for g in groups.values())
                and groups['candidate']['gained']>0,qualification=False,authority=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed detector')
    rows = grade(read(OUT/'predictions.json'))
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print(s,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(sys.argv[2])
