"""Retrospective study of image-pair zero-motion bias. No actuation or recovery credit."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_preload_reference as base
from phase4_preload_reference import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock
import phase4_passive_confirmation as earlier
from phase4_hold_face import io,source,CHOICE,SHAPE
import phase4_post_hold as physical
from phase4_hold_adjacent import span

ID = 'phase4_hold_self_flow_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_hold_self_flow_worker.py'
V16 = 'phase4_visual_resume_v16'
PINS = {**earlier.PINS,V16:base.GROUPS[V16][1]}
METHODS = ('native','calibrated')


def plan():
    files = [Path(__file__),Path(base.__file__),Path(earlier.__file__),Path(source.__file__),
             Path(physical.__file__),WORKER,ROOT/'scripts/task/phase4_hold_adjacent.py',
             ROOT/'scripts/vision/phase4_hold_contour_fit.py',HOME/'phase4_hold_visible_v2/profile.json']
    files.extend(WORKER.with_name(name+'.py') for name in (
        'phase4_hold_face_worker','phase4_hold_measured_worker','phase4_hold_flow',
        'phase4_hold_local_worker','s2u3a_outboard_reader_v2','s2b_m6a_online_observer'))
    for name,pin in PINS.items():
        p = HOME/name/('resume' if name==V16 else 'recovery')
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==s['scores']
              and sha(p.parent/'lock.json')==s['physical'] and sha(p/'lock.json')==s['lock'],
              'changed original report')
        files.extend([p/'summary.json',p/'scores.json',p/'lock.json',p.parent/'lock.json'])
    return dict(id=ID,parents=PINS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Exploratory. All retained first two stroke HD direct reads plus parked recovery reads '
               'from six known batches, including refusals and empty histories. Compare identical '
               'frozen fields to subtracting forward(R,R) on the reference grid and backward(C,C) '
               'on the current grid. Keep visibility, cycle, point agreement, segmentation, depth, '
               'same rows and action thresholds. Verify all native replies before adjacent rescue '
               'and report historical final decisions separately. One missing reference and one '
               'missing current depth control per nonempty history. Score against measured spans '
               'only after sealing. No independent motion challenge, new trajectories or authority.')


def events(d):
    rows = {}
    for tag,event in d.get('hold',{}).items():
        f = d['observations'].get(tag,d.get(tag))
        rows[tag] = event,f,f['steps']
    for tag in d.get('recovery',{}).get('observed',[]):
        f = d[tag]
        check(tag not in rows and f['consumed'] and f['stamp']==f['before']['stamp'],'wrong recovery')
        rows[tag] = f['event'],f,f['before']['tick']
    check(not rows or (list(rows)[:2]==['arrival','confirm'] and rows['arrival'][2]==144),
          'missing reference or confirmation')
    return rows


def frame(folder,files,tag,f):
    path = folder/(tag+'.npz')
    check(sha(path)==files[folder.name+'/'+path.name] and f['stamp']==f['shutter']['stamp'],
          'unbound photograph')
    with np.load(path,allow_pickle=False) as pack:
        check(pack.files==['rgb','depth','valid'],'unexpected input')
        rgb,z,valid = arrays = tuple(pack[key] for key in pack.files)
    check(np.array_equal(z>0.,valid) and valid.any()
          and f['digest']==source.sensor.optics.fingerprint(arrays),'changed pixels')
    return source.select((rgb,z),source.axes(CHOICE))


def compare(ask,pair):
    result = ask(CHOICE,pair)
    check(result.pop('alignment')==CHOICE,'different optics')
    for method in METHODS:
        result[method]['alignment'] = CHOICE
    return result


def absent(ask,pair):
    result = compare(ask,pair)
    for method in METHODS:
        item = result[method]
        check((item['current'] or item)['measurement']['action']=='missing','accepted missing depth')
    return True


def replay(ask,key):
    folder,files,d = base.history(key)
    records = {}
    controls = []
    for tag,(event,f,_) in events(d).items():
        now = frame(folder,files,tag,f)
        if tag=='arrival':
            ref = now
        ids = [source.sensor.optics.fingerprint(a) for a in (ref,now)]
        check(ids==event['ids'],'wrong pair')
        result = compare(ask,(ref,now))
        check(result['native']==event.get('initial_reply',event['reply']),'changed direct observation '+key+'/'+tag)
        records[tag] = dict(result,ids=ids)
        if tag=='confirm':
            zero = np.zeros_like(ref[1])
            controls = [absent(ask,((ref[0],zero),now)),absent(ask,(ref,(now[0],zero)))]
    return dict(records=records,controls=controls)


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    raw = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),io.channel(
            source.sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        blank = np.zeros((*SHAPE,3),np.uint8)
        zero = np.zeros(SHAPE,np.float32)
        absent(ask,((blank,zero),(blank+1,zero)))
        for name in PINS:
            for slot in SLOTS:
                key = name+'/'+slot
                raw[key] = replay(ask,key)
            print(name,'locked inputs reproduced',flush=True)
    check(spec==plan(),'changed inputs')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def verify(result):
    a,b = [result[k] for k in METHODS]
    check(all(a[k]==b[k] for k in ('measurement','facts','points','alignment')),'changed anchor')
    if a['current'] is None:
        check(a==b and result['trace'] is None,'changed self pair')
        return
    check(a['current']['points']==b['current']['points']
          and all(a['filter'][k]==b['filter'][k] for k in ('reference','current')),'changed detector')
    for method in METHODS:
        log = result['trace'][method]
        mask = np.asarray(log['common'],bool)
        check(mask.shape==(4,2) and log['common']==result['trace']['native']['common'],'different visibility')
        for k,limit in (('cycle',1.5),('distance',4.)):
            values = np.asarray(log[k],float)
            check(values.shape==mask.shape,'missing residual')
            mask &= (values>=0.)&(values<=limit)
        check(mask.tolist()==log['accepted'] and mask.sum(0).tolist()==
              [result[method]['filter']['agreement'][i] for i in (0,2)],'different flow gates')


def evaluate(report,before,after):
    observed = report['current'] or report
    m = observed['measurement']
    check(m==span(report,observed),'different width gates')
    truth = physical.grade(m,before,after)
    return dict(action=m['action'],rows=m['rows'],mm=m['e_out_mm'],actual=truth)


def grade(raw):
    rows = {}
    check(list(raw)==[n+'/'+s for n in PINS for s in SLOTS],'omitted slot')
    for key,packet in raw.items():
        p,files,d = base.history(key)
        original = events(d)
        check(list(packet['records'])==list(original) and packet['controls']==[True,True]*bool(original),
              'incomplete replay')
        row = rows[key] = {}
        if not original:
            continue
        for name in ('support.npz','result.json'):
            check(sha(p/name)==files[p.name+'/'+name],'changed support record')
        with np.load(p/'support.npz',allow_pickle=False) as pack:
            nodes = pack['nodes']
        monitor = read(p/'result.json')['monitor']
        check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes).all(),'invalid material')
        for tag,(event,f,tick) in original.items():
            item = packet['records'][tag]
            check(144<=tick<=len(nodes) and monitor[tick-1]['time_s']==f['stamp']
                  and item['ids']==event['ids'] and item['native']==event.get('initial_reply',event['reply']),
                  'unreproduced observation')
            verify(item)
            scores = {m:evaluate(item[m],nodes[143],nodes[tick-1]) for m in METHODS}
            scores['original'] = evaluate(event['reply'],nodes[143],nodes[tick-1])
            row[tag] = dict(scores,tick=tick,adjacent='adjacent' in event)
    return rows


def agrees(point):
    return point['actual'] is not None and point['actual']['agrees']


def stats(records):
    out = {}
    for k in (*METHODS,'original'):
        points = [r[k] for r in records]
        errors = [abs(p['actual']['error_mm']) for p in points if p['actual']]
        out[k] = dict(actions=dict(Counter(p['action'] for p in points)),agree=sum(map(agrees,points)),
                      false_in_band=sum(p['action']=='in_band' and not agrees(p) for p in points),
                      physical=dict(Counter(p['actual']['action'] for p in points if p['actual'])),
                      mae_mm=float(np.mean(errors)) if errors else None)
    common = [r for r in records if all(r[k]['actual'] for k in METHODS)]
    out['common'] = dict(n=len(common),mae_mm={
        k:float(np.mean([abs(r[k]['actual']['error_mm']) for r in common])) if common else None
        for k in METHODS})
    out.update(n=len(records),adjacent=sum(r['adjacent'] for r in records),
               lost=sum(agrees(r['original']) and not agrees(r['calibrated']) for r in records),
               gained=sum(not agrees(r['original']) and agrees(r['calibrated']) for r in records))
    return out


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in PINS for s in SLOTS],'wrong cohort')
    groups = {n:stats([r for s in SLOTS for t,r in rows[n+'/'+s].items() if t!='arrival']) for n in PINS}
    total = stats([r for row in rows.values() for t,r in row.items() if t!='arrival'])
    n = sum(bool(row) for row in rows.values())
    return dict(slots=len(rows),anchors=n,depth_controls=2*n,groups=groups,paired=total,
                authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['paired'],'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
